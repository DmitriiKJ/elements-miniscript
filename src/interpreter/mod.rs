// Written in 2019 by Sanket Kanjular and Andrew Poelstra
// SPDX-License-Identifier: CC0-1.0

//! Interpreter
//!
//! Provides a Miniscript-based script interpreter which can be used to
//! iterate over the set of conditions satisfied by a spending transaction,
//! assuming that the spent coin was descriptor controlled.
//!

use std::borrow::Borrow;
use std::fmt;
use std::str::FromStr;

use bitcoin;
use elements::hashes::{hash160, ripemd160, sha256, Hash, HashEngine};
use elements::{self, EcdsaSighashType, LockTime, SchnorrSighashType, Sequence, Sighash, secp256k1_zkp, sighash};

use crate::extensions::{CovExtArgs, ParseableExt, TxEnv};
use crate::miniscript::context::{NoChecks, SigType};
use crate::miniscript::ScriptContext;
use crate::{hash256, util, Descriptor, ElementsSig, Miniscript, Terminal, ToPublicKey};

mod error;
mod inner;
mod stack;

pub use self::error::Error;
use self::error::PkEvalErrInner;
pub use self::stack::{Element, Stack};
use crate::{elementssig_from_rawsig, CovenantExt, Extension, MiniscriptKey};

extern "C" {
    pub fn ffi_shrincs_verify(
        msg_ptr: *const u8,
        msg_len: usize,
        sig_ptr: *const u8,
        sig_len: u32,
        pk_ptr: *const u8,
    ) -> bool;
}

pub fn verify_shrincs_signature(message: &[u8], signature: &[u8], pubkey: &[u8]) -> bool {
    assert!(message.len() == 32);
    assert!(pubkey.len() == 32);
    unsafe {
        ffi_shrincs_verify(
            message.as_ptr(),
            message.len(),
            signature.as_ptr(),
            signature.len() as u32,
            pubkey.as_ptr()
        )
    }
}

/// An iterable Miniscript-structured representation of the spending of a coin
pub struct Interpreter<'txin, Ext: Extension> {
    inner: inner::Inner<Ext>,
    stack: Stack<'txin>,
    /// For non-Taproot spends, the scriptCode; for Taproot script-spends, this
    /// is the leaf script; for key-spends it is `None`.
    script_code: Option<elements::Script>,
    age: Sequence,
    lock_time: LockTime,
}

// A type representing functions for checking signatures that accept both
// Ecdsa and Schnorr signatures

/// A type for representing signatures supported as of bitcoin core 22.0
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeySigPair {
    /// A Full public key and corresponding Ecdsa signature
    Ecdsa(bitcoin::PublicKey, ElementsSig),
    /// A x-only key and corresponding Schnorr signature
    Schnorr(bitcoin::key::XOnlyPublicKey, elements::SchnorrSig),
    /// Shrincs and corresponding signature
    Shrincs([u8; 32], Vec<u8>)
}

impl KeySigPair {
    /// Obtain a pair of ([`bitcoin::PublicKey`], [`ElementsSig`]) from [`KeySigPair`]
    pub fn as_ecdsa(&self) -> Option<(bitcoin::PublicKey, ElementsSig)> {
        match self {
            KeySigPair::Ecdsa(pk, sig) => Some((*pk, *sig)),
            KeySigPair::Schnorr(_, _) => None,
            KeySigPair::Shrincs(_, _) => None,
        }
    }

    /// Obtain a pair of ([`bitcoin::key::XOnlyPublicKey`], [`elements::SchnorrSig`]) from [`KeySigPair`]
    pub fn as_schnorr(&self) -> Option<(bitcoin::key::XOnlyPublicKey, elements::SchnorrSig)> {
        match self {
            KeySigPair::Ecdsa(_, _) => None,
            KeySigPair::Schnorr(pk, sig) => Some((*pk, *sig)),
            KeySigPair::Shrincs(_, _) => None,
        }
    }
}

/// This type is exported in elements-miniscript because it also captures information
/// about the type of Extension. For rust-miniscript, this is not an issue because there
/// are no extensions.
/// Internally used enum for different types of bitcoin keys
/// Even though we implement MiniscriptKey for BitcoinKey, we make sure that there
/// are little mis-use
/// - The only constructors for this are only called in from_txdata that take care
///   using the correct enum variant
/// - This does not implement ToPublicKey to avoid context dependant encoding/decoding of 33/32
///   byte keys. This allows us to keep a single NoChecks context instead of a context for
///   for NoChecksSchnorr/NoChecksEcdsa.
// Long term TODO: There really should be not be any need for Miniscript<Pk: MiniscriptKey> struct
// to have the Pk: MiniscriptKey bound. The bound should be on all of it's methods. That would
// require changing Miniscript struct to three generics Miniscript<Pk, Pkh, Ctx> and bound on
// all of the methods of Miniscript to ensure that Pkh = Pk::Hash
#[derive(Hash, Eq, Ord, PartialEq, PartialOrd, Clone, Copy, Debug)]
pub enum BitcoinKey {
    /// Full key
    Fullkey(bitcoin::PublicKey),
    /// Xonly key
    XOnlyPublicKey(bitcoin::key::XOnlyPublicKey),
}

impl BitcoinKey {
    fn to_pubkeyhash(self, sig_type: SigType) -> hash160::Hash {
        match self {
            BitcoinKey::Fullkey(pk) => pk.to_pubkeyhash(sig_type),
            BitcoinKey::XOnlyPublicKey(pk) => pk.to_pubkeyhash(sig_type),
        }
    }
}

// Displayed in full 33 byte representation. X-only keys are displayed with 0x02 prefix
impl fmt::Display for BitcoinKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BitcoinKey::Fullkey(pk) => pk.to_public_key().fmt(f),
            BitcoinKey::XOnlyPublicKey(pk) => pk.to_public_key().fmt(f),
        }
    }
}

impl From<bitcoin::PublicKey> for BitcoinKey {
    fn from(pk: bitcoin::PublicKey) -> Self {
        BitcoinKey::Fullkey(pk)
    }
}

impl From<bitcoin::key::XOnlyPublicKey> for BitcoinKey {
    fn from(xpk: bitcoin::key::XOnlyPublicKey) -> Self {
        BitcoinKey::XOnlyPublicKey(xpk)
    }
}

impl MiniscriptKey for BitcoinKey {
    type Sha256 = sha256::Hash;
    type Hash256 = hash256::Hash;
    type Ripemd160 = ripemd160::Hash;
    type Hash160 = hash160::Hash;

    fn num_der_paths(&self) -> usize {
        0
    }
}

impl<'txin> Interpreter<'txin, CovenantExt<CovExtArgs>> {
    /// Constructs an interpreter from the data of a spending transaction
    ///
    /// Accepts a signature-validating function. If you are willing to trust
    /// that ECSDA signatures are valid, this can be set to the constant true
    /// function; otherwise, it should be a closure containing a sighash and
    /// secp context, which can actually verify a given signature.
    /// For downstream cursom implementations of [`Extension`], use [`Interpreter::from_txdata_ext`]
    pub fn from_txdata(
        spk: &elements::Script,
        script_sig: &'txin elements::Script,
        witness: &'txin [Vec<u8>],
        age: Sequence,       // CSV, relative lock time.
        lock_time: LockTime, // CLTV, absolute lock time.
    ) -> Result<Self, Error> {
        Interpreter::from_txdata_ext(spk, script_sig, witness, age, lock_time)
    }
}

impl<'txin, Ext> Interpreter<'txin, Ext>
where
    Ext: ParseableExt,
{
    /// Constructs an interpreter from the data of a spending transaction
    ///
    /// Accepts a signature-validating function. If you are willing to trust
    /// that ECSDA signatures are valid, this can be set to the constant true
    /// function; otherwise, it should be a closure containing a sighash and
    /// secp context, which can actually verify a given signature.
    pub fn from_txdata_ext(
        spk: &elements::Script,
        script_sig: &'txin elements::Script,
        witness: &'txin [Vec<u8>],
        age: Sequence,       // CSV, relative lock time.
        lock_time: LockTime, // CLTV, absolute lock time.
    ) -> Result<Self, Error> {
        let (inner, stack, script_code) = inner::from_txdata(spk, script_sig, witness)?;
        Ok(Interpreter {
            inner,
            stack,
            script_code,
            age,
            lock_time,
        })
    }

    /// Same as [`Interpreter::iter`], but allows for a custom verification function.
    /// See [Self::iter_assume_sigs] for a simpler API without information about Prevouts
    /// but skips the signature verification
    pub fn iter_custom<'iter>(
        &'iter self,
        verify_sig: Box<dyn FnMut(&KeySigPair) -> bool + 'iter>,
        txenv: Option<&'txin TxEnv<'txin, 'txin>>,
    ) -> Iter<'txin, 'iter, Ext> {
        Iter {
            verify_sig,
            public_key: if let inner::Inner::PublicKey(ref pk, _) = self.inner {
                Some(pk)
            } else {
                None
            },
            state: match self.inner {
                inner::Inner::Script(ref ms, _) => vec![NodeEvaluationState {
                    node: ms,
                    n_evaluated: 0,
                    n_satisfied: 0,
                }],
                inner::Inner::CovScript(ref _pk, ref ms) => vec![NodeEvaluationState {
                    node: ms,
                    n_evaluated: 0,
                    n_satisfied: 0,
                }],
                inner::Inner::PublicKey(ref _pk, _) => vec![],
            },
            // Cloning the references to elements of stack should be fine as it allows
            // call interpreter.iter() without mutating interpreter
            stack: self.stack.clone(),
            age: self.age,
            lock_time: self.lock_time,
            cov: if let inner::Inner::CovScript(ref pk, ref _ms) = self.inner {
                Some(pk)
            } else {
                None
            },
            has_errored: false,
            txenv,
            sig_type: self.sig_type(),
        }
    }

    /// Verify a signature for a given transaction and prevout information
    /// This is a low level API, [`Interpreter::iter`] or [`Interpreter::iter_assume_sigs`]
    /// should satisfy most use-cases.
    /// Returns false if
    /// - the signature verification fails
    /// - the input index is out of range
    /// - Insufficient sighash information is present
    /// - sighash single without corresponding output
    // TODO: Create a good first isse to change this to error
    pub fn verify_sig<C: secp256k1_zkp::Verification, T: Borrow<elements::TxOut>>(
        &self,
        secp: &secp256k1_zkp::Secp256k1<C>,
        tx: &elements::Transaction,
        input_idx: usize,
        prevouts: &sighash::Prevouts<'_, T>,
        genesis_hash: elements::BlockHash,
        sig: &KeySigPair,
    ) -> bool {
        fn get_prevout<'u, T: Borrow<elements::TxOut>>(
            prevouts: &'u sighash::Prevouts<'u, T>,
            input_index: usize,
        ) -> Option<&'u T> {
            match prevouts {
                sighash::Prevouts::One(index, prevout) => {
                    if input_index == *index {
                        Some(prevout)
                    } else {
                        None
                    }
                }
                sighash::Prevouts::All(prevouts) => prevouts.get(input_index),
            }
        }
        let mut cache = elements::sighash::SighashCache::new(tx);
        match sig {
            KeySigPair::Ecdsa(key, ecdsa_sig) => {
                let script_pubkey = self.script_code.as_ref().expect("Legacy have script code");
                let sighash = if self.is_legacy() {
                    cache.legacy_sighash(input_idx, script_pubkey, ecdsa_sig.1)
                } else if self.is_segwit_v0() {
                    let amt = match get_prevout(prevouts, input_idx) {
                        Some(txout) => txout.borrow().value,
                        None => return false,
                    };
                    cache.segwitv0_sighash(input_idx, script_pubkey, amt, ecdsa_sig.1)
                } else {
                    // taproot(or future) signatures in segwitv0 context
                    return false;
                };
                let msg =
                    secp256k1_zkp::Message::from_digest_slice(sighash.as_ref()).expect("32 byte");
                secp.verify_ecdsa(&msg, &ecdsa_sig.0, &key.inner).is_ok()
            }
            KeySigPair::Schnorr(xpk, schnorr_sig) => {
                let sighash_msg = if self.is_taproot_v1_key_spend() {
                    cache.taproot_key_spend_signature_hash(
                        input_idx,
                        prevouts,
                        schnorr_sig.hash_ty,
                        genesis_hash,
                    )
                } else if self.is_taproot_v1_script_spend() {
                    let tap_script = self.script_code.as_ref().expect(
                        "Internal Hack: Saving leaf script instead\
                        of script code for script spend",
                    );
                    let leaf_hash =
                        elements::sighash::ScriptPath::with_defaults(tap_script).leaf_hash();
                    cache.taproot_script_spend_signature_hash(
                        input_idx,
                        prevouts,
                        leaf_hash,
                        schnorr_sig.hash_ty,
                        genesis_hash,
                    )
                } else {
                    // schnorr sigs in ecdsa descriptors
                    return false;
                };
                let msg = sighash_msg.map(|hash| {
                    secp256k1_zkp::Message::from_digest_slice(hash.as_ref()).expect("32 byte")
                });
                let success =
                    msg.map(|msg| secp.verify_schnorr(&schnorr_sig.sig, &msg, xpk).is_ok());
                success.unwrap_or(false) // unwrap_or_default checks for errors, while success would have checksig results
            }
            KeySigPair::Shrincs(key, sig) => {
                let script_pubkey = self.script_code.as_ref().expect("Legacy have script code");
                let sighash_array = if self.is_legacy() {
                    let sighash = cache.legacy_sighash(input_idx, script_pubkey, EcdsaSighashType::from_u32(*sig.last().unwrap() as u32));
                    *sighash.as_byte_array()
                } else if self.is_segwit_v0() {
                    let amt = match get_prevout(prevouts, input_idx) {
                        Some(txout) => txout.borrow().value,
                        None => return false,
                    };
                    let sighash = cache.segwitv0_sighash(input_idx, script_pubkey, amt, EcdsaSighashType::from_u32(*sig.last().unwrap() as u32));
                    *sighash.as_byte_array()
                } else if self.is_taproot_v1_script_spend() {
                    let tap_script = self.script_code.as_ref().expect(
                        "Internal Hack: Saving leaf script instead\
                        of script code for script spend",
                    );
                    let leaf_hash =
                        elements::sighash::ScriptPath::with_defaults(tap_script).leaf_hash();
                    let sighash = cache.taproot_script_spend_signature_hash(
                        input_idx,
                        prevouts,
                        leaf_hash,
                        SchnorrSighashType::from_u8(*sig.last().unwrap()).unwrap(),
                        genesis_hash,
                    ).unwrap();
                    *sighash.as_byte_array()
                } else {
                    return false;
                };

                verify_shrincs_signature(&sighash_array, &sig[..sig.len() - 1], key)
            }
        }
    }

    /// Creates an iterator over the satisfied spending conditions
    ///
    /// Returns all satisfied constraints, even if they were redundant (i.e. did
    /// not contribute to the script being satisfied). For example, if a signature
    /// were provided for an `and_b(Pk,false)` fragment, that signature will be
    /// returned, even though the entire and_b must have failed and must not have
    /// been used.
    ///
    /// In case the script is actually dissatisfied, this may return several values
    /// before ultimately returning an error.
    ///
    /// Not all fields are used by legacy/segwitv0 descriptors; if you are sure this is a legacy
    /// spend (you can check with the `is_legacy\is_segwitv0` method) you can provide dummy data for
    /// the amount/prevouts/genesis_hash.
    /// - For legacy outputs, no information about prevouts is required
    /// - For segwitv0 outputs, prevout at corresponding index with correct amount must be provided
    /// - For taproot outputs, information about all prevouts must be supplied and genesis_hash must be supplied
    pub fn iter<'iter, C: secp256k1_zkp::Verification>(
        &'iter self,
        secp: &'iter secp256k1_zkp::Secp256k1<C>,
        txenv: &'txin TxEnv, // actually a 'prevouts, but 'prevouts: 'iter
        genesis_hash: elements::BlockHash, // required for sighash computation in BIP341
    ) -> Iter<'txin, 'iter, Ext> {
        self.iter_custom(
            Box::new(move |sig| {
                self.verify_sig(
                    secp,
                    txenv.tx(),
                    txenv.idx(),
                    &sighash::Prevouts::All(txenv.spent_utxos()),
                    genesis_hash,
                    sig,
                )
            }),
            Some(txenv),
        )
    }

    /// Creates an iterator over the satisfied spending conditions without checking signatures
    pub fn iter_assume_sigs<'iter>(&'iter self) -> Iter<'txin, 'iter, Ext> {
        self.iter_custom(Box::new(|_| true), None)
    }

    /// Outputs a "descriptor" string which reproduces the spent coins
    ///
    /// This may not represent the original descriptor used to produce the transaction,
    /// since it cannot distinguish between sorted and unsorted multisigs (and anyway
    /// it can only see the final keys, keyorigin info is lost in serializing to Bitcoin).
    ///
    /// If you are using the interpreter as a sanity check on a transaction,
    /// it is worthwhile to try to parse this as a descriptor using `from_str`
    /// which will check standardness and consensus limits, which the interpreter
    /// does not do on its own. Or use the `inferred_descriptor` method which
    /// does this for you.
    pub fn inferred_descriptor_string(&self) -> String {
        match self.inner {
            inner::Inner::PublicKey(ref pk, inner::PubkeyType::Pk) => format!("elpk({})", pk),
            inner::Inner::PublicKey(ref pk, inner::PubkeyType::Pkh) => format!("elpkh({})", pk),
            inner::Inner::PublicKey(ref pk, inner::PubkeyType::Wpkh) => format!("elwpkh({})", pk),
            inner::Inner::PublicKey(ref pk, inner::PubkeyType::ShWpkh) => {
                format!("elsh(wpkh({}))", pk)
            }
            inner::Inner::PublicKey(ref pk, inner::PubkeyType::Tr) => {
                // In tr descriptors, normally the internal key is represented inside the tr part
                // But there is no way to infer the internal key from output descriptor status
                // instead we infer a rawtr.
                // Note that rawtr is parsing is currently not supported.
                format!("rawtr_not_supported_yet({})", pk)
            }
            inner::Inner::Script(ref ms, inner::ScriptType::Bare) => format!("{}", ms),
            inner::Inner::Script(ref ms, inner::ScriptType::Sh) => format!("elsh({})", ms),
            inner::Inner::Script(ref ms, inner::ScriptType::Wsh) => format!("elwsh({})", ms),
            inner::Inner::Script(ref ms, inner::ScriptType::ShWsh) => format!("elsh(wsh({}))", ms),
            inner::Inner::CovScript(ref pk, ref ms) => {
                // always wsh for now
                format!("elcovwsh({},{})", pk, ms)
            }
            inner::Inner::Script(ref ms, inner::ScriptType::Tr) => {
                // Hidden paths are still under discussion, once the spec is finalized, we can support
                // rawnode and raw leaf.
                format!("eltr(hidden_paths_not_yet_supported,{})", ms)
            }
        }
    }

    /// Whether this is a pre-segwit spend
    pub fn is_legacy(&self) -> bool {
        match self.inner {
            inner::Inner::PublicKey(_, inner::PubkeyType::Pk) => true,
            inner::Inner::PublicKey(_, inner::PubkeyType::Pkh) => true,
            inner::Inner::PublicKey(_, inner::PubkeyType::Wpkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::ShWpkh) => false, // lol "sorta"
            inner::Inner::PublicKey(_, inner::PubkeyType::Tr) => false,     // lol "sorta"
            inner::Inner::Script(_, inner::ScriptType::Bare) => false,
            inner::Inner::Script(_, inner::ScriptType::Sh) => true,
            inner::Inner::Script(_, inner::ScriptType::Wsh) => false,
            inner::Inner::Script(_, inner::ScriptType::ShWsh) => false, // lol "sorta"
            inner::Inner::CovScript(..) => false,
            inner::Inner::Script(_, inner::ScriptType::Tr) => false,
        }
    }

    /// Whether this is a segwit spend
    pub fn is_segwit_v0(&self) -> bool {
        match self.inner {
            inner::Inner::PublicKey(_, inner::PubkeyType::Pk) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Pkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Wpkh) => true,
            inner::Inner::PublicKey(_, inner::PubkeyType::ShWpkh) => true, // lol "sorta"
            inner::Inner::PublicKey(_, inner::PubkeyType::Tr) => false,
            inner::Inner::Script(_, inner::ScriptType::Bare) => false,
            inner::Inner::Script(_, inner::ScriptType::Sh) => false,
            inner::Inner::Script(_, inner::ScriptType::Wsh) => true,
            inner::Inner::Script(_, inner::ScriptType::ShWsh) => true, // lol "sorta"
            inner::Inner::Script(_, inner::ScriptType::Tr) => false,
            inner::Inner::CovScript(_, _) => true,
        }
    }

    /// Whether this is a taproot key spend
    pub fn is_taproot_v1_key_spend(&self) -> bool {
        match self.inner {
            inner::Inner::PublicKey(_, inner::PubkeyType::Pk) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Pkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Wpkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::ShWpkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Tr) => true,
            inner::Inner::Script(_, inner::ScriptType::Bare) => false,
            inner::Inner::Script(_, inner::ScriptType::Sh) => false,
            inner::Inner::Script(_, inner::ScriptType::Wsh) => false,
            inner::Inner::Script(_, inner::ScriptType::ShWsh) => false,
            inner::Inner::Script(_, inner::ScriptType::Tr) => false,
            inner::Inner::CovScript(_, _) => false,
        }
    }

    /// Whether this is a taproot script spend
    pub fn is_taproot_v1_script_spend(&self) -> bool {
        match self.inner {
            inner::Inner::PublicKey(_, inner::PubkeyType::Pk) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Pkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Wpkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::ShWpkh) => false,
            inner::Inner::PublicKey(_, inner::PubkeyType::Tr) => false,
            inner::Inner::Script(_, inner::ScriptType::Bare) => false,
            inner::Inner::Script(_, inner::ScriptType::Sh) => false,
            inner::Inner::Script(_, inner::ScriptType::Wsh) => false,
            inner::Inner::Script(_, inner::ScriptType::ShWsh) => false,
            inner::Inner::Script(_, inner::ScriptType::Tr) => true,
            inner::Inner::CovScript(_, _) => false,
        }
    }

    /// Signature type of the spend
    pub fn sig_type(&self) -> SigType {
        match self.inner {
            inner::Inner::PublicKey(_, inner::PubkeyType::Tr) => SigType::Schnorr,
            inner::Inner::Script(_, inner::ScriptType::Tr) => SigType::Schnorr,
            inner::Inner::PublicKey(_, inner::PubkeyType::Pk)
            | inner::Inner::PublicKey(_, inner::PubkeyType::Pkh)
            | inner::Inner::PublicKey(_, inner::PubkeyType::Wpkh)
            | inner::Inner::PublicKey(_, inner::PubkeyType::ShWpkh)
            | inner::Inner::Script(_, inner::ScriptType::Bare)
            | inner::Inner::Script(_, inner::ScriptType::Sh)
            | inner::Inner::Script(_, inner::ScriptType::Wsh)
            | inner::Inner::Script(_, inner::ScriptType::ShWsh)
            | inner::Inner::CovScript(_, _) => SigType::Ecdsa,
        }
    }

    /// Outputs a "descriptor" which reproduces the spent coins
    ///
    /// This may not represent the original descriptor used to produce the transaction,
    /// since it cannot distinguish between sorted and unsorted multisigs (and anyway
    /// it can only see the final keys, keyorigin info is lost in serializing to Bitcoin).
    /// x-only keys are translated to [`bitcoin::PublicKey`] with 0x02 prefix.
    pub fn inferred_descriptor(
        &self,
    ) -> Result<Descriptor<bitcoin::PublicKey, CovenantExt<CovExtArgs>>, crate::Error> {
        Descriptor::from_str(&self.inferred_descriptor_string())
    }
}

/// Type of HashLock used for SatisfiedConstraint structure
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HashLockType {
    ///SHA 256 hashlock
    Sha256(sha256::Hash),
    ///Hash 256 hashlock
    Hash256(hash256::Hash),
    ///Hash160 hashlock
    Hash160(hash160::Hash),
    ///Ripemd160 hashlock
    Ripemd160(ripemd160::Hash),
}

/// A satisfied Miniscript condition (Signature, Hashlock, Timelock)
/// 'intp represents the lifetime of descriptor and `stack represents
/// the lifetime of witness
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SatisfiedConstraint<Ext: Extension> {
    ///Public key and corresponding signature
    PublicKey {
        /// KeySig pair
        key_sig: KeySigPair,
    },
    ///PublicKeyHash, corresponding pubkey and signature
    PublicKeyHash {
        /// The pubkey hash
        keyhash: hash160::Hash,
        /// public key and signature
        key_sig: KeySigPair,
    },
    /// 
    ShrincsPublicKey {
        pk: [u8; 32],
        sig: Vec<u8>,
    },
    ///Hashlock and preimage for SHA256
    HashLock {
        /// The type of Hashlock
        hash: HashLockType,
        /// The preimage used for satisfaction
        preimage: [u8; 32],
    },
    ///Relative Timelock for CSV.
    RelativeTimelock {
        /// The value of RelativeTimelock
        n: Sequence,
    },
    ///Absolute Timelock for CLTV.
    AbsoluteTimelock {
        /// The value of Absolute timelock
        n: LockTime,
    },

    /// Elements
    /// Check Version eq
    VerEq {
        /// The version of transaction
        n: u32,
    },

    /// Serialized outputs of this transaction start
    /// this prefix
    OutputsPref {
        /// The version of transaction
        pref: Vec<u8>,
    },

    /// Extension Interpreter
    Ext {
        /// Extension
        ext: Box<Ext>,
    },
}

///This is used by the interpreter to know which evaluation state a AstemElem is.
///This is required because whenever a same node(for eg. OrB) appears on the stack, we don't
///know if the left child has been evaluated or not. And based on the result on
///the top of the stack, we need to decide whether to execute right child or not.
///This is also useful for wrappers and thresholds which push a value on the stack
///depending on evaluation of the children.
struct NodeEvaluationState<'intp, Ext>
where
    Ext: Extension,
{
    ///The node which is being evaluated
    node: &'intp Miniscript<BitcoinKey, NoChecks, Ext>,
    ///number of children evaluated
    n_evaluated: usize,
    ///number of children satisfied
    n_satisfied: usize,
}

/// Iterator over all the constraints satisfied by a completed scriptPubKey
/// and witness stack
///
/// Returns all satisfied constraints, even if they were redundant (i.e. did
/// not contribute to the script being satisfied). For example, if a signature
/// were provided for an `and_b(Pk,false)` fragment, that signature will be
/// returned, even though the entire and_b must have failed and must not have
/// been used.
///
/// In case the script is actually dissatisfied, this may return several values
/// before ultimately returning an error.
pub struct Iter<'intp, 'txin: 'intp, Ext>
where
    Ext: Extension,
{
    verify_sig: Box<dyn FnMut(&KeySigPair) -> bool + 'intp>,
    public_key: Option<&'intp BitcoinKey>,
    state: Vec<NodeEvaluationState<'intp, Ext>>,
    stack: Stack<'txin>,
    txenv: Option<&'txin TxEnv<'txin, 'txin>>,
    age: Sequence,
    lock_time: LockTime,
    cov: Option<&'intp BitcoinKey>,
    has_errored: bool,
    sig_type: SigType,
}

///Iterator for Iter
impl<'intp, 'txin: 'intp, Ext> Iterator for Iter<'intp, 'txin, Ext>
where
    NoChecks: ScriptContext,
    Ext: ParseableExt,
{
    type Item = Result<SatisfiedConstraint<Ext>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.has_errored {
            // Stop yielding values after the first error
            None
        } else {
            let res = self.iter_next();
            if let Some(Err(_)) = res {
                self.has_errored = true;
            }
            res
        }
    }
}

impl<'intp, 'txin: 'intp, Ext> Iter<'intp, 'txin, Ext>
where
    NoChecks: ScriptContext,
    Ext: ParseableExt,
{
    /// Helper function to push a NodeEvaluationState on state stack
    fn push_evaluation_state(
        &mut self,
        node: &'intp Miniscript<BitcoinKey, NoChecks, Ext>,
        n_evaluated: usize,
        n_satisfied: usize,
    ) {
        self.state.push(NodeEvaluationState {
            node,
            n_evaluated,
            n_satisfied,
        })
    }

    /// Helper function to step the iterator
    fn iter_next(&mut self) -> Option<Result<SatisfiedConstraint<Ext>, Error>> {
        while let Some(node_state) = self.state.pop() {
            //non-empty stack
            match node_state.node.node {
                Terminal::True => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    self.stack.push(stack::Element::Satisfied);
                }
                Terminal::False => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    self.stack.push(stack::Element::Dissatisfied);
                }
                Terminal::PkK(ref pk) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_pk(&mut self.verify_sig, *pk);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::PkH(ref pk) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_pkh(
                        &mut self.verify_sig,
                        pk.to_pubkeyhash(self.sig_type),
                        self.sig_type,
                    );
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::RawPkH(ref pkh) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self
                        .stack
                        .evaluate_pkh(&mut self.verify_sig, *pkh, self.sig_type);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::After(ref n) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    return Some(self.stack.evaluate_after(LockTime::from(*n), self.lock_time));
                }
                Terminal::Older(ref n) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    return Some(self.stack.evaluate_older(*n, self.age));
                }
                Terminal::Sha256(ref hash) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_sha256(hash);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::Hash256(ref hash) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_hash256(hash);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::Hash160(ref hash) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_hash160(hash);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::Ripemd160(ref hash) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    let res = self.stack.evaluate_ripemd160(hash);
                    if res.is_some() {
                        return res;
                    }
                }
                Terminal::Ext(ref ext) => {
                    let res = ext.evaluate(&mut self.stack, self.txenv);
                    match res {
                        Ok(true) => {
                            return Some(Ok(SatisfiedConstraint::Ext {
                                ext: Box::new(ext.clone()),
                            }))
                        }
                        Err(e) => return Some(Err(e)),
                        Ok(false) => {}
                    }
                }
                Terminal::Alt(ref sub) | Terminal::Swap(ref sub) | Terminal::Check(ref sub) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    self.push_evaluation_state(sub, 0, 0);
                }
                Terminal::DupIf(ref sub) if node_state.n_evaluated == 0 => match self.stack.pop() {
                    Some(stack::Element::Dissatisfied) => {
                        self.stack.push(stack::Element::Dissatisfied);
                    }
                    Some(stack::Element::Satisfied) => {
                        self.push_evaluation_state(node_state.node, 1, 1);
                        self.push_evaluation_state(sub, 0, 0);
                    }
                    Some(stack::Element::Push(_v)) => {
                        return Some(Err(Error::UnexpectedStackElementPush))
                    }
                    None => return Some(Err(Error::UnexpectedStackEnd)),
                },
                Terminal::DupIf(ref _sub) if node_state.n_evaluated == 1 => {
                    self.stack.push(stack::Element::Satisfied);
                }
                Terminal::ZeroNotEqual(ref sub) | Terminal::Verify(ref sub)
                    if node_state.n_evaluated == 0 =>
                {
                    self.push_evaluation_state(node_state.node, 1, 0);
                    self.push_evaluation_state(sub, 0, 0);
                }
                Terminal::Verify(ref _sub) if node_state.n_evaluated == 1 => {
                    match self.stack.pop() {
                        Some(stack::Element::Satisfied) => (),
                        Some(_) => return Some(Err(Error::VerifyFailed)),
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::ZeroNotEqual(ref _sub) if node_state.n_evaluated == 1 => {
                    match self.stack.pop() {
                        Some(stack::Element::Dissatisfied) => {
                            self.stack.push(stack::Element::Dissatisfied)
                        }
                        Some(_) => self.stack.push(stack::Element::Satisfied),
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::NonZero(ref sub) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    match self.stack.last() {
                        Some(&stack::Element::Dissatisfied) => (),
                        Some(_) => self.push_evaluation_state(sub, 0, 0),
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::AndV(ref left, ref right) => {
                    debug_assert_eq!(node_state.n_evaluated, 0);
                    debug_assert_eq!(node_state.n_satisfied, 0);
                    self.push_evaluation_state(right, 0, 0);
                    self.push_evaluation_state(left, 0, 0);
                }
                Terminal::OrB(ref left, ref _right) | Terminal::AndB(ref left, ref _right)
                    if node_state.n_evaluated == 0 =>
                {
                    self.push_evaluation_state(node_state.node, 1, 0);
                    self.push_evaluation_state(left, 0, 0);
                }
                Terminal::OrB(ref _left, ref right) | Terminal::AndB(ref _left, ref right)
                    if node_state.n_evaluated == 1 =>
                {
                    match self.stack.pop() {
                        Some(stack::Element::Dissatisfied) => {
                            self.push_evaluation_state(node_state.node, 2, 0);
                            self.push_evaluation_state(right, 0, 0);
                        }
                        Some(stack::Element::Satisfied) => {
                            self.push_evaluation_state(node_state.node, 2, 1);
                            self.push_evaluation_state(right, 0, 0);
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::AndB(ref _left, ref _right) if node_state.n_evaluated == 2 => {
                    match self.stack.pop() {
                        Some(stack::Element::Satisfied) if node_state.n_satisfied == 1 => {
                            self.stack.push(stack::Element::Satisfied)
                        }
                        Some(_) => self.stack.push(stack::Element::Dissatisfied),
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::AndOr(ref left, ref _right, _)
                | Terminal::OrC(ref left, ref _right)
                | Terminal::OrD(ref left, ref _right)
                    if node_state.n_evaluated == 0 =>
                {
                    self.push_evaluation_state(node_state.node, 1, 0);
                    self.push_evaluation_state(left, 0, 0);
                }
                Terminal::OrB(ref _left, ref _right) if node_state.n_evaluated == 2 => {
                    match self.stack.pop() {
                        Some(stack::Element::Dissatisfied) if node_state.n_satisfied == 0 => {
                            self.stack.push(stack::Element::Dissatisfied)
                        }
                        Some(_) => {
                            self.stack.push(stack::Element::Satisfied);
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::OrC(ref _left, ref right) if node_state.n_evaluated == 1 => {
                    match self.stack.pop() {
                        Some(stack::Element::Satisfied) => (),
                        Some(stack::Element::Dissatisfied) => {
                            self.push_evaluation_state(right, 0, 0)
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::OrD(ref _left, ref right) if node_state.n_evaluated == 1 => {
                    match self.stack.pop() {
                        Some(stack::Element::Satisfied) => {
                            self.stack.push(stack::Element::Satisfied)
                        }
                        Some(stack::Element::Dissatisfied) => {
                            self.push_evaluation_state(right, 0, 0)
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::AndOr(_, ref left, ref right) | Terminal::OrI(ref left, ref right) => {
                    match self.stack.pop() {
                        Some(stack::Element::Satisfied) => self.push_evaluation_state(left, 0, 0),
                        Some(stack::Element::Dissatisfied) => {
                            self.push_evaluation_state(right, 0, 0)
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::Thresh(ref _k, ref subs) if node_state.n_evaluated == 0 => {
                    self.push_evaluation_state(node_state.node, 1, 0);
                    self.push_evaluation_state(&subs[0], 0, 0);
                }
                Terminal::Thresh(k, ref subs) if node_state.n_evaluated == subs.len() => {
                    match self.stack.pop() {
                        Some(stack::Element::Dissatisfied) if node_state.n_satisfied == k => {
                            self.stack.push(stack::Element::Satisfied)
                        }
                        Some(stack::Element::Satisfied) if node_state.n_satisfied == k - 1 => {
                            self.stack.push(stack::Element::Satisfied)
                        }
                        Some(stack::Element::Satisfied) | Some(stack::Element::Dissatisfied) => {
                            self.stack.push(stack::Element::Dissatisfied)
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::Thresh(ref _k, ref subs) if node_state.n_evaluated != 0 => {
                    match self.stack.pop() {
                        Some(stack::Element::Dissatisfied) => {
                            self.push_evaluation_state(
                                node_state.node,
                                node_state.n_evaluated + 1,
                                node_state.n_satisfied,
                            );
                            self.push_evaluation_state(&subs[node_state.n_evaluated], 0, 0);
                        }
                        Some(stack::Element::Satisfied) => {
                            self.push_evaluation_state(
                                node_state.node,
                                node_state.n_evaluated + 1,
                                node_state.n_satisfied + 1,
                            );
                            self.push_evaluation_state(&subs[node_state.n_evaluated], 0, 0);
                        }
                        Some(stack::Element::Push(_v)) => {
                            return Some(Err(Error::UnexpectedStackElementPush))
                        }
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    }
                }
                Terminal::MultiA(k, ref subs) => {
                    if node_state.n_evaluated == subs.len() {
                        if node_state.n_satisfied == k {
                            self.stack.push(stack::Element::Satisfied);
                        } else {
                            self.stack.push(stack::Element::Dissatisfied);
                        }
                    } else {
                        // evaluate each key with as a pk
                        // note that evaluate_pk will error on non-empty incorrect sigs
                        // push 1 on satisfied sigs and push 0 on empty sigs
                        match self
                            .stack
                            .evaluate_pk(&mut self.verify_sig, subs[node_state.n_evaluated])
                        {
                            Some(Ok(x)) => {
                                self.push_evaluation_state(
                                    node_state.node,
                                    node_state.n_evaluated + 1,
                                    node_state.n_satisfied + 1,
                                );
                                match self.stack.pop() {
                                    Some(..) => return Some(Ok(x)),
                                    None => return Some(Err(Error::UnexpectedStackEnd)),
                                }
                            }
                            None => {
                                self.push_evaluation_state(
                                    node_state.node,
                                    node_state.n_evaluated + 1,
                                    node_state.n_satisfied,
                                );
                                match self.stack.pop() {
                                    Some(..) => {} // not-satisfied, look for next key
                                    None => return Some(Err(Error::UnexpectedStackEnd)),
                                }
                            }
                            x => return x, //forward errors as is
                        }
                    }
                }
                Terminal::Multi(ref k, ref subs) if node_state.n_evaluated == 0 => {
                    let len = self.stack.len();
                    if len < k + 1 {
                        return Some(Err(Error::InsufficientSignaturesMultiSig));
                    } else {
                        //Non-sat case. If the first sig is empty, others k elements must
                        //be empty.
                        match self.stack.last() {
                            Some(&stack::Element::Dissatisfied) => {
                                //Remove the extra zero from multi-sig check
                                let sigs = self.stack.split_off(len - (k + 1));
                                let nonsat = sigs
                                    .iter()
                                    .map(|sig| *sig == stack::Element::Dissatisfied)
                                    .filter(|empty| *empty)
                                    .count();
                                if nonsat == *k + 1 {
                                    self.stack.push(stack::Element::Dissatisfied);
                                } else {
                                    return Some(Err(Error::MissingExtraZeroMultiSig));
                                }
                            }
                            None => return Some(Err(Error::UnexpectedStackEnd)),
                            _ => {
                                match self
                                    .stack
                                    .evaluate_multi(&mut self.verify_sig, &subs[subs.len() - 1])
                                {
                                    Some(Ok(x)) => {
                                        self.push_evaluation_state(
                                            node_state.node,
                                            node_state.n_evaluated + 1,
                                            node_state.n_satisfied + 1,
                                        );
                                        return Some(Ok(x));
                                    }
                                    None => self.push_evaluation_state(
                                        node_state.node,
                                        node_state.n_evaluated + 1,
                                        node_state.n_satisfied,
                                    ),
                                    x => return x, //forward errors as is
                                }
                            }
                        }
                    }
                }
                Terminal::Multi(k, ref subs) => {
                    if node_state.n_satisfied == k {
                        //multi-sig bug: Pop extra 0
                        if let Some(stack::Element::Dissatisfied) = self.stack.pop() {
                            self.stack.push(stack::Element::Satisfied);
                        } else {
                            return Some(Err(Error::MissingExtraZeroMultiSig));
                        }
                    } else if node_state.n_evaluated == subs.len() {
                        return Some(Err(Error::MultiSigEvaluationError));
                    } else {
                        match self.stack.evaluate_multi(
                            &mut self.verify_sig,
                            &subs[subs.len() - node_state.n_evaluated - 1],
                        ) {
                            Some(Ok(x)) => {
                                self.push_evaluation_state(
                                    node_state.node,
                                    node_state.n_evaluated + 1,
                                    node_state.n_satisfied + 1,
                                );
                                return Some(Ok(x));
                            }
                            None => self.push_evaluation_state(
                                node_state.node,
                                node_state.n_evaluated + 1,
                                node_state.n_satisfied,
                            ),
                            x => return x, //forward errors as is
                        }
                    }
                }
                Terminal::PkShrincs(ref pk) => {
                    let top_elem = match self.stack.pop() {
                        Some(elem) => elem,
                        None => return Some(Err(Error::UnexpectedStackEnd)),
                    };

                    let is_empty = match top_elem {
                        stack::Element::Push(slice) => slice.is_empty(),
                        stack::Element::Dissatisfied => true,
                        _ => false,
                    };

                    if is_empty {
                        self.stack.push(stack::Element::Dissatisfied);
                    } else {
                        let first_part = match top_elem {
                            stack::Element::Push(slice) => slice,
                            _ => return Some(Err(Error::UnexpectedStackEnd)),
                        };

                        if first_part.len() != 1 {
                            return Some(Err(Error::InvalidShrincsSignature(pk.clone())));
                        }

                        let mut sig_parts = vec![];

                        let parts_amount = if first_part[0] == 0xff {
                            11
                        } else {
                            4 + first_part[0]
                        };

                        for _ in 1..parts_amount {
                            match self.stack.pop() {
                                Some(stack::Element::Push(slice)) => sig_parts.push(slice),
                                Some(stack::Element::Satisfied) => sig_parts.push(&[1]),
                                _ => return Some(Err(Error::UnexpectedStackEnd)), 
                            }
                        }

                        sig_parts.reverse();
                        let full_sig = sig_parts.concat();

                        let key_sig = KeySigPair::Shrincs(*pk.as_array().unwrap(), full_sig.clone());
                        let is_valid = (self.verify_sig)(&key_sig);

                        if is_valid {
                            self.stack.push(stack::Element::Satisfied);
                            return Some(Ok(SatisfiedConstraint::ShrincsPublicKey {
                                pk: *pk.as_array().unwrap(),
                                sig: full_sig,
                            }));
                        } else {
                            return Some(Err(Error::InvalidShrincsSignature(pk.clone())));
                        }
                    }
                }
                Terminal::MultiShrincs(k, ref subs) => {
                    if node_state.n_evaluated == subs.len() {
                        if node_state.n_satisfied == k {
                            self.stack.push(stack::Element::Satisfied);
                        } else {
                            self.stack.push(stack::Element::Dissatisfied);
                        }
                    }
                    else {
                        let top_elem = match self.stack.pop() {
                            Some(elem) => elem,
                            None => return Some(Err(Error::UnexpectedStackEnd)),
                        };

                        let is_empty = match top_elem {
                            stack::Element::Push(slice) => slice.is_empty(),
                            stack::Element::Dissatisfied => true,
                            _ => false,
                        };

                        if is_empty {
                            self.push_evaluation_state(
                                node_state.node,
                                node_state.n_evaluated + 1,
                                node_state.n_satisfied,
                            );
                        } else {
                            let first_part = match top_elem {
                                stack::Element::Push(slice) => slice,
                                _ => return Some(Err(Error::UnexpectedStackEnd)),
                            };

                            if first_part.len() != 1 {
                                return Some(Err(Error::InvalidShrincsSignature(subs[node_state.n_evaluated].clone())));
                            }

                            let mut sig_parts = vec![];

                            let parts_amount = if first_part[0] == 0xff {
                                11
                            } else {
                                4 + first_part[0]
                            };

                            for _ in 1..parts_amount {
                                match self.stack.pop() {
                                    Some(stack::Element::Push(slice)) => sig_parts.push(slice),
                                    Some(stack::Element::Satisfied) => sig_parts.push(&[1]),
                                    _ => return Some(Err(Error::UnexpectedStackEnd)), 
                                }
                            }

                            sig_parts.reverse();
                            let full_sig = sig_parts.concat();

                            let key_sig = KeySigPair::Shrincs(*subs[node_state.n_evaluated].as_array().unwrap(), full_sig.clone());
                            let is_valid = (self.verify_sig)(&key_sig);

                            if is_valid {
                                self.push_evaluation_state(
                                    node_state.node,
                                    node_state.n_evaluated + 1,
                                    node_state.n_satisfied + 1,
                                );
                                
                                let matched_key = subs[node_state.n_evaluated].clone();
                                
                                return Some(Ok(SatisfiedConstraint::ShrincsPublicKey {
                                    pk: *matched_key.as_array().unwrap(),
                                    sig: sig_parts.concat(),
                                }));
                            } else {
                                return Some(Err(Error::InvalidShrincsSignature(subs[node_state.n_evaluated].clone()))); 
                            }
                        }
                    }
                }
                //All other match patterns should not be reached in any valid
                //type checked Miniscript
                _ => return Some(Err(Error::CouldNotEvaluate)),
            };
        }

        //state empty implies that either the execution has terminated or we have a
        //Pk based descriptor or a Covenant descriptor
        if let Some(pk) = self.cov {
            // First verify the top of Miniscript.
            // At this point, the stack must contain 13 elements
            // pop the satisfied top and verify the covenant code.
            if self.stack.pop() != Some(stack::Element::Satisfied) {
                return Some(Err(Error::IncorrectCovenantWitness));
            }
            if self.stack.len() != 12 {
                return Some(Err(Error::UnexpectedStackEnd));
            }
            // safe to unwrap 12 times
            for i in 0..12 {
                if let Err(e) = self.stack[i].try_push() {
                    return Some(Err(e));
                }
            }
            let mut ser_sig = Vec::new();
            // 1.29 errors
            {
                let sighash_bytes = self.stack[1].as_push().expect("Push checked above");
                let sighash_u32 = util::slice_to_u32_le(sighash_bytes);
                let sighash_ty = EcdsaSighashType::from_u32(sighash_u32);
                let sig_vec = self.stack[0].as_push().expect("Size checked above");
                ser_sig.extend(sig_vec);
                ser_sig.push(sighash_ty as u8);
            }

            if let Ok(sig) = verify_sersig(&mut self.verify_sig, pk, &ser_sig) {
                //Signature check successful, set cov to None to
                //terminate the next() function in the subsequent call
                self.cov = None;
                // Do the checkSigFromStackCheck
                let sighash_msg: Vec<u8> = self.stack.0[1..]
                    .iter()
                    .rev()
                    .flat_map(|x| Vec::from(x.as_push().expect("Push checked above")))
                    .collect();
                let mut eng = Sighash::engine();
                eng.input(&sighash_msg);
                let sighash_u256 = Sighash::from_engine(eng);
                let msg =
                    elements::secp256k1_zkp::Message::from_digest_slice(&sighash_u256[..]).unwrap();

                // Legacy Cov scripts only operate on Ecdsa key sig pairs
                let (ec_pk, ecdsa_sig) = match sig {
                    KeySigPair::Ecdsa(pk, sig) => (pk, sig.0),
                    KeySigPair::Schnorr(_, _) => {
                        unreachable!("Internal error: Legacy cov check in schnorr sigs")
                    }
                    KeySigPair::Shrincs(_, _) => {
                        unreachable!("Internal error: Legacy cov check in shrincs sigs")
                    }
                };
                // Creating a context is no-longer expensive
                let secp = secp256k1_zkp::Secp256k1::verification_only();
                if secp.verify_ecdsa(&msg, &ecdsa_sig, &ec_pk.inner).is_err() {
                    return Some(Err(Error::PkEvaluationError(PkEvalErrInner::from(*pk))));
                }
                self.stack.0.clear();
                self.stack.push(stack::Element::Satisfied);
                return Some(Ok(SatisfiedConstraint::PublicKey { key_sig: sig }));
            } else {
                return Some(Err(Error::PkEvaluationError(PkEvalErrInner::from(*pk))));
            }
        }
        if let Some(pk) = self.public_key {
            if let Some(stack::Element::Push(sig)) = self.stack.pop() {
                if let Ok(key_sig) = verify_sersig(&mut self.verify_sig, pk, sig) {
                    //Signature check successful, set public_key to None to
                    //terminate the next() function in the subsequent call
                    self.public_key = None;
                    self.stack.push(stack::Element::Satisfied);
                    Some(Ok(SatisfiedConstraint::PublicKey { key_sig }))
                } else {
                    Some(Err(Error::PkEvaluationError(PkEvalErrInner::from(*pk))))
                }
            } else {
                Some(Err(Error::UnexpectedStackEnd))
            }
        } else {
            //All the script has been executed.
            //Check that the stack must contain exactly 1 satisfied element
            if self.stack.pop() == Some(stack::Element::Satisfied) && self.stack.is_empty() {
                None
            } else {
                Some(Err(Error::ScriptSatisfactionError))
            }
        }
    }
}

/// Helper function to verify serialized signature
fn verify_sersig<'txin>(
    verify_sig: &mut Box<dyn FnMut(&KeySigPair) -> bool + 'txin>,
    pk: &BitcoinKey,
    sigser: &[u8],
) -> Result<KeySigPair, Error> {
    match pk {
        BitcoinKey::Fullkey(pk) => {
            let ecdsa_sig = elementssig_from_rawsig(sigser)?;
            let key_sig_pair = KeySigPair::Ecdsa(*pk, ecdsa_sig);
            if verify_sig(&key_sig_pair) {
                Ok(key_sig_pair)
            } else {
                Err(Error::InvalidEcdsaSignature(*pk))
            }
        }
        BitcoinKey::XOnlyPublicKey(x_only_pk) => {
            let schnorr_sig = elements::SchnorrSig::from_slice(sigser)?;
            let key_sig_pair = KeySigPair::Schnorr(*x_only_pk, schnorr_sig);
            if verify_sig(&key_sig_pair) {
                Ok(key_sig_pair)
            } else {
                Err(Error::InvalidSchnorrSignature(*x_only_pk))
            }
        }
    }
}

#[cfg(test)]
mod tests {

    use std::collections::HashMap;

    use bitcoin::{self, XOnlyPublicKey};
    use bitcoin::hashes::{hash160, ripemd160, sha256, Hash};
    use elements::taproot::{LeafVersion, TaprootBuilder};
    use elements::{BlockHash, Script, TxOut};
    use elements::secp256k1_zkp::{self, Secp256k1};
    type Tapscript = Miniscript<XOnlyPublicKey, Tap, NoExt>;

    use super::inner::ToNoChecks;
    use super::*;
    use crate::miniscript::analyzable::ExtParams;
    use crate::miniscript::context::NoChecks;
    use crate::{ElementsSig, Miniscript, NoExt, Tap, ToPublicKey};

    fn setup_keys_sigs(
        n: usize,
    ) -> (
        Vec<bitcoin::PublicKey>,
        Vec<Vec<u8>>,
        Vec<ElementsSig>,
        secp256k1_zkp::Message,
        Secp256k1<secp256k1_zkp::All>,
        Vec<bitcoin::key::XOnlyPublicKey>,
        Vec<elements::SchnorrSig>,
        Vec<Vec<u8>>,
    ) {
        let secp = secp256k1_zkp::Secp256k1::new();
        let msg =
            secp256k1_zkp::Message::from_digest_slice(&b"Yoda: btc, I trust. HODL I must!"[..])
                .expect("32 bytes");
        let mut pks = vec![];
        let mut ecdsa_sigs = vec![];
        let mut der_sigs = vec![];
        let mut x_only_pks = vec![];
        let mut schnorr_sigs = vec![];
        let mut ser_schnorr_sigs = vec![];

        let mut sk = [0; 32];
        for i in 1..n + 1 {
            sk[0] = i as u8;
            sk[1] = (i >> 8) as u8;
            sk[2] = (i >> 16) as u8;

            let sk = secp256k1_zkp::SecretKey::from_slice(&sk[..]).expect("secret key");
            let pk = bitcoin::PublicKey {
                inner: secp256k1_zkp::PublicKey::from_secret_key(&secp, &sk),
                compressed: true,
            };
            let sig = secp.sign_ecdsa(&msg, &sk);
            ecdsa_sigs.push((sig, elements::EcdsaSighashType::All));
            let mut sigser = sig.serialize_der().to_vec();
            sigser.push(0x01); // sighash_all
            pks.push(pk);
            der_sigs.push(sigser);

            let keypair = bitcoin::key::Keypair::from_secret_key(&secp, &sk);
            let (x_only_pk, _parity) = bitcoin::key::XOnlyPublicKey::from_keypair(&keypair);
            x_only_pks.push(x_only_pk);
            let schnorr_sig = secp.sign_schnorr_with_aux_rand(&msg, &keypair, &[0u8; 32]);
            let schnorr_sig = elements::SchnorrSig {
                sig: schnorr_sig,
                hash_ty: elements::SchnorrSighashType::Default,
            };
            ser_schnorr_sigs.push(schnorr_sig.to_vec());
            schnorr_sigs.push(schnorr_sig);
        }
        (
            pks,
            der_sigs,
            ecdsa_sigs,
            msg,
            secp,
            x_only_pks,
            schnorr_sigs,
            ser_schnorr_sigs,
        )
    }

    #[test]
    fn sat_constraints() {
        let (pks, der_sigs, ecdsa_sigs, sighash, secp, xpks, schnorr_sigs, ser_schnorr_sigs) =
            setup_keys_sigs(10);
        let secp_ref = &secp;
        let vfyfn = |pksig: &KeySigPair| match pksig {
            KeySigPair::Ecdsa(pk, ecdsa_sig) => secp_ref
                .verify_ecdsa(&sighash, &ecdsa_sig.0, &pk.inner)
                .is_ok(),
            KeySigPair::Schnorr(xpk, schnorr_sig) => secp_ref
                .verify_schnorr(&schnorr_sig.sig, &sighash, xpk)
                .is_ok(),
            KeySigPair::Shrincs(_, _) => true,
        };

        fn from_stack<'txin, 'elem>(
            verify_fn: Box<dyn FnMut(&KeySigPair) -> bool + 'elem>,
            stack: Stack<'txin>,
            ms: &'elem Miniscript<BitcoinKey, NoChecks, NoExt>,
        ) -> Iter<'elem, 'txin, NoExt> {
            Iter {
                verify_sig: verify_fn,
                stack,
                public_key: None,
                state: vec![NodeEvaluationState {
                    node: ms,
                    n_evaluated: 0,
                    n_satisfied: 0,
                }],
                age: Sequence::from_height(1002),
                lock_time: LockTime::from_height(1002).unwrap(),
                cov: None,
                has_errored: false,
                txenv: None,
                sig_type: SigType::Ecdsa,
            }
        }

        let pk = no_checks_ms(&format!("c:pk_k({})", pks[0]));
        let pkh = no_checks_ms(&format!("c:pk_h({})", pks[1]));
        //Time
        let after = no_checks_ms(&format!("after({})", 1000));
        let older = no_checks_ms(&format!("older({})", 1000));
        //Hashes
        let preimage = [0xab; 32];
        let sha256_hash = sha256::Hash::hash(&preimage);
        let sha256 = no_checks_ms(&format!("sha256({})", sha256_hash));
        let hash256_hash = hash256::Hash::hash(&preimage);
        let hash256 = no_checks_ms(&format!("hash256({})", hash256_hash));
        let hash160_hash = hash160::Hash::hash(&preimage);
        let hash160 = no_checks_ms(&format!("hash160({})", hash160_hash));
        let ripemd160_hash = ripemd160::Hash::hash(&preimage);
        let ripemd160 = no_checks_ms(&format!("ripemd160({})", ripemd160_hash));

        let stack = Stack::from(vec![stack::Element::Push(&der_sigs[0])]);
        let constraints = from_stack(Box::new(vfyfn), stack, &pk);
        let pk_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();

        assert_eq!(
            pk_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKey {
                key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
            }]
        );

        //Check Pk failure with wrong signature
        let stack = Stack::from(vec![stack::Element::Dissatisfied]);
        let constraints = from_stack(Box::new(vfyfn), stack, &pk);

        let pk_err: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert!(pk_err.is_err());

        //Check Pkh
        let pk_bytes = pks[1].to_public_key().to_bytes();
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[1]),
            stack::Element::Push(&pk_bytes),
        ]);
        let constraints = from_stack(Box::new(vfyfn), stack, &pkh);
        let pkh_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            pkh_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKeyHash {
                keyhash: pks[1].to_pubkeyhash(SigType::Ecdsa),
                key_sig: KeySigPair::Ecdsa(pks[1], ecdsa_sigs[1])
            }]
        );

        //Check After
        let stack = Stack::from(vec![]);
        let constraints = from_stack(Box::new(vfyfn), stack, &after);
        let after_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            after_satisfied.unwrap(),
            vec![SatisfiedConstraint::AbsoluteTimelock {
                n: LockTime::from_height(1000).unwrap()
            }]
        );

        //Check Older
        let stack = Stack::from(vec![]);
        let constraints = from_stack(Box::new(vfyfn), stack, &older);
        let older_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            older_satisfied.unwrap(),
            vec![SatisfiedConstraint::RelativeTimelock {
                n: Sequence::from_height(1000)
            }]
        );

        //Check Sha256
        let stack = Stack::from(vec![stack::Element::Push(&preimage)]);
        let constraints = from_stack(Box::new(vfyfn), stack, &sha256);
        let sah256_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            sah256_satisfied.unwrap(),
            vec![SatisfiedConstraint::HashLock {
                hash: HashLockType::Sha256(sha256_hash),
                preimage,
            }]
        );

        //Check Shad256
        let stack = Stack::from(vec![stack::Element::Push(&preimage)]);
        let constraints = from_stack(Box::new(vfyfn), stack, &hash256);
        let sha256d_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            sha256d_satisfied.unwrap(),
            vec![SatisfiedConstraint::HashLock {
                hash: HashLockType::Hash256(hash256_hash),
                preimage,
            }]
        );

        //Check hash160
        let stack = Stack::from(vec![stack::Element::Push(&preimage)]);
        let constraints = from_stack(Box::new(vfyfn), stack, &hash160);
        let hash160_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            hash160_satisfied.unwrap(),
            vec![SatisfiedConstraint::HashLock {
                hash: HashLockType::Hash160(hash160_hash),
                preimage,
            }]
        );

        //Check ripemd160
        let stack = Stack::from(vec![stack::Element::Push(&preimage)]);
        let constraints = from_stack(Box::new(vfyfn), stack, &ripemd160);
        let ripemd160_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();

        assert_eq!(
            ripemd160_satisfied.unwrap(),
            vec![SatisfiedConstraint::HashLock {
                hash: HashLockType::Ripemd160(ripemd160_hash),
                preimage,
            }]
        );

        //Check AndV
        let pk_bytes = pks[1].to_public_key().to_bytes();
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[1]),
            stack::Element::Push(&pk_bytes),
            stack::Element::Push(&der_sigs[0]),
        ]);
        let elem = no_checks_ms(&format!("and_v(vc:pk_k({}),c:pk_h({}))", pks[0], pks[1]));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let and_v_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            and_v_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
                },
                SatisfiedConstraint::PublicKeyHash {
                    keyhash: pks[1].to_pubkeyhash(SigType::Ecdsa),
                    key_sig: KeySigPair::Ecdsa(pks[1], ecdsa_sigs[1])
                }
            ]
        );

        //Check AndB
        let stack = Stack::from(vec![
            stack::Element::Push(&preimage),
            stack::Element::Push(&der_sigs[0]),
        ]);
        let elem = no_checks_ms(&format!(
            "and_b(c:pk_k({}),sjtv:sha256({}))",
            pks[0], sha256_hash
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let and_b_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            and_b_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
                },
                SatisfiedConstraint::HashLock {
                    hash: HashLockType::Sha256(sha256_hash),
                    preimage,
                }
            ]
        );

        //Check AndOr
        let stack = Stack::from(vec![
            stack::Element::Push(&preimage),
            stack::Element::Push(&der_sigs[0]),
        ]);
        let elem = no_checks_ms(&format!(
            "andor(c:pk_k({}),jtv:sha256({}),c:pk_h({}))",
            pks[0], sha256_hash, pks[1],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let and_or_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            and_or_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
                },
                SatisfiedConstraint::HashLock {
                    hash: HashLockType::Sha256(sha256_hash),
                    preimage,
                }
            ]
        );

        //AndOr second satisfaction path
        let pk_bytes = pks[1].to_public_key().to_bytes();
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[1]),
            stack::Element::Push(&pk_bytes),
            stack::Element::Dissatisfied,
        ]);
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let and_or_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            and_or_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKeyHash {
                keyhash: pks[1].to_pubkeyhash(SigType::Ecdsa),
                key_sig: KeySigPair::Ecdsa(pks[1], ecdsa_sigs[1])
            }]
        );

        //Check OrB
        let stack = Stack::from(vec![
            stack::Element::Push(&preimage),
            stack::Element::Dissatisfied,
        ]);
        let elem = no_checks_ms(&format!(
            "or_b(c:pk_k({}),sjtv:sha256({}))",
            pks[0], sha256_hash
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let or_b_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            or_b_satisfied.unwrap(),
            vec![SatisfiedConstraint::HashLock {
                hash: HashLockType::Sha256(sha256_hash),
                preimage,
            }]
        );

        //Check OrD
        let stack = Stack::from(vec![stack::Element::Push(&der_sigs[0])]);
        let elem = no_checks_ms(&format!(
            "or_d(c:pk_k({}),jtv:sha256({}))",
            pks[0], sha256_hash
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let or_d_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            or_d_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKey {
                key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
            }]
        );

        //Check OrC
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[0]),
            stack::Element::Dissatisfied,
        ]);
        let elem = no_checks_ms(&format!(
            "t:or_c(jtv:sha256({}),vc:pk_k({}))",
            sha256_hash, pks[0]
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let or_c_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            or_c_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKey {
                key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
            }]
        );

        //Check OrI
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[0]),
            stack::Element::Dissatisfied,
        ]);
        let elem = no_checks_ms(&format!(
            "or_i(jtv:sha256({}),c:pk_k({}))",
            sha256_hash, pks[0]
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let or_i_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            or_i_satisfied.unwrap(),
            vec![SatisfiedConstraint::PublicKey {
                key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
            }]
        );

        //Check Thres
        let stack = Stack::from(vec![
            stack::Element::Push(&der_sigs[0]),
            stack::Element::Push(&der_sigs[1]),
            stack::Element::Push(&der_sigs[2]),
            stack::Element::Dissatisfied,
            stack::Element::Dissatisfied,
        ]);
        let elem = no_checks_ms(&format!(
            "thresh(3,c:pk_k({}),sc:pk_k({}),sc:pk_k({}),sc:pk_k({}),sc:pk_k({}))",
            pks[4], pks[3], pks[2], pks[1], pks[0],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let thresh_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            thresh_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[2], ecdsa_sigs[2])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[1], ecdsa_sigs[1])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
                }
            ]
        );

        // Check multi
        let stack = Stack::from(vec![
            stack::Element::Dissatisfied,
            stack::Element::Push(&der_sigs[2]),
            stack::Element::Push(&der_sigs[1]),
            stack::Element::Push(&der_sigs[0]),
        ]);
        let elem = no_checks_ms(&format!(
            "multi(3,{},{},{},{},{})",
            pks[4], pks[3], pks[2], pks[1], pks[0],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let multi_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert_eq!(
            multi_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[0], ecdsa_sigs[0])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[1], ecdsa_sigs[1])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Ecdsa(pks[2], ecdsa_sigs[2])
                },
            ]
        );

        // Error multi: Invalid order of sigs
        let stack = Stack::from(vec![
            stack::Element::Dissatisfied,
            stack::Element::Push(&der_sigs[0]),
            stack::Element::Push(&der_sigs[2]),
            stack::Element::Push(&der_sigs[1]),
        ]);
        let elem = no_checks_ms(&format!(
            "multi(3,{},{},{},{},{})",
            pks[4], pks[3], pks[2], pks[1], pks[0],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let multi_error: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert!(multi_error.is_err());

        // multi_a tests
        let stack = Stack::from(vec![
            stack::Element::Dissatisfied,
            stack::Element::Dissatisfied,
            stack::Element::Push(&ser_schnorr_sigs[2]),
            stack::Element::Push(&ser_schnorr_sigs[1]),
            stack::Element::Push(&ser_schnorr_sigs[0]),
        ]);

        let elem = x_only_no_checks_ms(&format!(
            "multi_a(3,{},{},{},{},{})",
            xpks[0], xpks[1], xpks[2], xpks[3], xpks[4],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let multi_a_satisfied: Result<Vec<SatisfiedConstraint<NoExt>>, Error> =
            constraints.collect();
        assert_eq!(
            multi_a_satisfied.unwrap(),
            vec![
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Schnorr(xpks[0], schnorr_sigs[0])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Schnorr(xpks[1], schnorr_sigs[1])
                },
                SatisfiedConstraint::PublicKey {
                    key_sig: KeySigPair::Schnorr(xpks[2], schnorr_sigs[2])
                },
            ]
        );

        // multi_a tests: wrong order of sigs
        let stack = Stack::from(vec![
            stack::Element::Dissatisfied,
            stack::Element::Push(&ser_schnorr_sigs[2]),
            stack::Element::Push(&ser_schnorr_sigs[1]),
            stack::Element::Push(&ser_schnorr_sigs[0]),
            stack::Element::Dissatisfied,
        ]);

        let elem = x_only_no_checks_ms(&format!(
            "multi_a(3,{},{},{},{},{})",
            xpks[0], xpks[1], xpks[2], xpks[3], xpks[4],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack.clone(), &elem);

        let multi_a_error: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert!(multi_a_error.is_err());

        // multi_a wrong thresh: k = 2, but three sigs
        let elem = x_only_no_checks_ms(&format!(
            "multi_a(2,{},{},{},{},{})",
            xpks[0], xpks[1], xpks[2], xpks[3], xpks[4],
        ));
        let constraints = from_stack(Box::new(vfyfn), stack.clone(), &elem);

        let multi_a_error: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert!(multi_a_error.is_err());

        // multi_a correct thresh, but small stack
        let elem = x_only_no_checks_ms(&format!(
            "multi_a(3,{},{},{},{},{},{})",
            xpks[0], xpks[1], xpks[2], xpks[3], xpks[4], xpks[5]
        ));
        let constraints = from_stack(Box::new(vfyfn), stack, &elem);

        let multi_a_error: Result<Vec<SatisfiedConstraint<NoExt>>, Error> = constraints.collect();
        assert!(multi_a_error.is_err());
    }

    // By design there is no support for parse a miniscript with BitcoinKey
    // because it does not implement FromStr
    fn no_checks_ms(ms: &str) -> Miniscript<BitcoinKey, NoChecks> {
        // Parsing should allow raw hashes in the interpreter
        let elem: Miniscript<bitcoin::PublicKey, NoChecks> =
            Miniscript::from_str_ext(ms, &ExtParams::allow_all()).unwrap();
        elem.to_no_checks_ms()
    }

    fn x_only_no_checks_ms(ms: &str) -> Miniscript<BitcoinKey, NoChecks> {
        let elem: Miniscript<bitcoin::key::XOnlyPublicKey, NoChecks> =
            Miniscript::from_str_ext(ms, &ExtParams::allow_all()).unwrap();
        elem.to_no_checks_ms()
    }

    #[test]
    fn test_interpreter_shrincs() {
        let key_a = "c1df2f9fb6d83b72d1f86ce437cba3d787e72eb15fa6d02f4d970d1fb68af392";
        let key_b = "fe274289268819e7eb1f03c1c09865466832c44b739a8df2425093c6065f1db5";

        let mut sig = vec![
            hex::decode("17d52f7dd2cef84a9d3cc974be920424").unwrap(),
            hex::decode("8b968f75e172bb5dfd7ded78a2e008d20557219de36f7488125c64c840ee01b3").unwrap(),
            hex::decode("aba2347b6f0e9fb231518b1fc83c52abefd874b16bc2c83383c28ad8b17091b3e9126e72d61053d75137b6bf47abc7e4cbecf631683ced204d1e40ef8749a70788b47f834c52eda75aab4ad8fde0e305f9345c4166a5e504f8ace83b3d85afa7e09a1bb9084bcb8e6cfdfd5e0e7da28de9f5efb28f87bbe6e2defa20a522a2476eb30ac161139dd1455254e36bde89c3ac9d03a1f9da2859b49d3e87982a041b83281ebda88a4c89379967e13a03f04e72acf143ce0d1b5230983105211777caa1ded18a8af356d9f3bac536400bc1bf548a8e959d6e832483c0677054eb761376cea694ca7e8f3ca446427f31f463288037c65a01fe00ad9946a34d808789884de789e5ffd514c22398700eb3d92fb744f7b0013bca3aaf9300c538ab2b0aa9fab9d12e0008065f92bbf36a3d79d2a9a26588d2db3793e9ae6c4a135aa2280f9b0f2d2fe4bef8a23a794e5bc7ee708db551ad0f804bafc85fb644b4c6af14971bd817f9fc038fc98e0f2742df7da000").unwrap(),
            hex::decode("87aae7bd2194f9c388d0e6b636ba991e2bf9e580cce5895a0f1fdfeae63e3e455500ea2d5635b8b3a8e915a0701e2ed27275026f78bfcf1dbfbd2f5799dbcd6ba302b2499c67bd14e519f6ef426fecc16a8a77355d098259e7e2bd80d95921767dcc92c773e5957ebb9ca86c871e18464b73475a2a14bfd671483b3ba5c3c95d25fe37d869a95031d54d193cebfdf56d57bf9ac75dfb930e156c7e276d8173501d29ec67b290b15cb27d345178b30a05f1ea4a3472fb93c6f9b641f77b7f2214999e389d1b284870b836b15f07fe17532fa21c024b8bbb6277c5c8c7fba3a1a8a1d0923b2af01676c5dcc7121dd7b4ec847c26f6cf606857cf06eb74e8ca5d41b3154e06f8c53b04829b98620a02925ecc5481104ccc8bd8f8c0dc2e01cfb2133e0a9a08dbd9732f382808bec341d54a20aafa57d50a1009211b73bb9689f64054b0b71c71f23039b13f6e46d78bcaf8c14673ee9440f8f397c64078b83e2757a846be2e269b260d03aa601f6d360867").unwrap(),
            hex::decode("b48bef261888f32b4e43b8fc6063cfd754de7d4e0a777beddf2ccf47c8699a1635e60f823d8cbcb9c2fccf0fc2b5965323be87ec1b2321e85269b10e21a95a1618f4c167c477201524e2393078a064865bde4aa4eb6869eb4f5eb6259f4c8f963031c8e193c6685c7571e8560cc86e6f33a17ba78d7f2c899792d8875d00040eba7fd6f46e5fa63cdf72ae784e074ab620ad7581c3db6cea3525978c19c69d58e143442645ecaf18d731d20bbc674b0d857d9350d11ed2ae3d782aaa4e1e2375965d80b5137902332b65128fe467ca67f247d9e0ce7a4e360bd76c73f678a7b8817b50f42d31751a7cc750a278e92844ab6f5d678471ac473b414ea01b046d6ae1574160fd8357a8856612d9929bb8e0e0afe846f299c8d51c77ab87d1155e4001fbb756e9d5b767ff1976af931984b55c13b75100c91214b040a0afa6c29d3c5f0bfdd80ac2529eabd8ff8e4fe4f090975e3d68eac16269c9d3f32a94b4cc4cad93446ff49653df53ac3eeafac28eee").unwrap(),
            hex::decode("beb33896a21f38dde15ffa398044e7597b6c42688e53dc89e50246061d6c1323287ebe71b243bae635c77518ed8acf24fe6388f6030665400e0154471a98f7179c94f671c3e306a206a54e4a2db505439b9fa4cfe982ce25e64e3b7eadf06d4632e4d6de48171b16a6a6b666d1d3cccbde57469d691d28135a5db29b73635bc6695864ea1729e3115d6763342f91891f68d1b3028afa51672d49c19209cf40cb48a739cc5216b969a7263050c9a2bdf87613f3c3fcf0a10b439ef2ea5bbfe7899ceb497b89b9adc7bc87962dde86c944c042785ce725476874520a853e659c8667c29563bbd553f6e3b09c921555a67029dd05574ac23fa4c247fa56f5b1556424a44f6648e31fbc0a0b2a7eed95b20b4018ace35101ce93fc56e717d9b0fdeee6c56081a2a0d87ac9ee59a05247107fd8e7b05178a09aa5e3e97546a854a70dd5b522527ae4466018b0d9011245351c44be49c17f136dd9f023458174914fd561dd8089a7479dd5a39b5f5bdc40e74d").unwrap(),
            hex::decode("66e13a86c81e10c4abb0ca4c44168471644f08188161641ee45ae7a2dd0d91b85f7808b5eb3340342a6e5fb44c0954f6c9814c95f202470202f193387d9b4706d0c3e693810e45175d224ff353657b0ea8cf70d30c8d36d79497d0e3505e748431f6cdaf57e7a1a63d1b3d12b2913083659c0022bb20551c620bf0f81566c661f913c1e3c1765b20e42ea38270d2a8ec0bea55c4a9319e986672b03f5b113d35d7a0a205b2b7f5ae3782cbfca6fe2265329fbb9b2d3e38b257b3a4a8d906d0ada7e407ff6ea6657f2c00afb0dc76a84a34442698f0ae74f4f3cc59aaee3e77caf2e3b3e96b9c22c2168175d3c445adeafbeb11ed34afcf65623fea10e8e4bc33c44ede042631aa288cc402f5011fd16cf9bb4412cce2f9164baa2fc7bf527519d17cf22a47bd090e9558d0bcb5b1ece0a544cc8efea91e323b9db422060472b0f31d0c9b4352c94da5de9a285ef9441ca0f7c62003db49656636f1e1215bcdd5e96b12749243d7eae5d70f892ffe8274").unwrap(),
            hex::decode("abd9b61995aa62b09df36cc40e1ba66147b4b7c7cb77822ee2fd686261a6496f0000013ba65f0b32a01a7ba3e039e48ed58575c8116ba5250c0412a44f550d368ef8a5e18fc3f3b5dfc20abeb5f29df438bf7681bf89a9d271d61001cf8c5f2da58c02f483df3f636f3f4e9e4677a2885161137335f3fbf90e489d449f8acc9f094afaa15a0ab4201cbd96aba4047d96d55ac6d798d731e0569eb781f558a0799199c21bd12260fb3bc637ad7660d7f389488fc9b56655d7e7ff18f2d60ecc8055a26097d442e1ebe3ffcf3185605374ededc30316459b24b35f1962707314792c06023cc6bba37f162f530eab5e7eb3f0aae4bfc3b63d8ebd859f09de6c3bf7cc0c5879205f310fccd1b2c6d0107fda53db09137a59edd28ec7ae29684953482b36ee6ff6c709aede5a12cbdf97656856e141e0e4f6f100db7b0865c816b21c1e6e997d605fa4e6effd9f3e35c8a71dd31af114e7f596dbcadf0775f62160c7326255ac312f670f9379e5119e4515f88975d2de9fbb71c248139b2f78e4f42296fc45ab9780cc02b1605385f38e7c4ad60c7d71f3c91eac6480f464fa31ca09eee89371be7022cb7d16aabcf1eb1e24c4ca17778893f70a5710c4caf664098ac399c64a9a4c733fd8983535712ab74136da7bee3daf032d0bac49fd4eeda37da8f77e2b").unwrap(),
            hex::decode("d51c36fcb91dd3b145e0f3fd71dae93c429c43c65ec54a3f7763d164ed3f7466000002cd8ae5d060c533b4a2e7c2921894ac3dcd1bdeef6d5c2a60d1e8269d39c9745362bc235842b4d335e04b7f806f6f65e28c7a9cd933f3fba3b9feb8cb1fb73b6020a69e5c9f4436103404eab36fc8ec15abb3ffb0413387ff70d6d67efd2ad6e47cf379860b34b36d76e2f0e0b7d3a529a887646f605850f51b4e12fc4977dce329240daa4886de827593eb8c1ba6827cfd77ecf231ea42688a6135f5b40c08fa0e2cc4db00854d8c95742591cf75a22e272533f7ae8f87756768aeb8ff89d4c73114ac1b3f2e7d6820cb2deb5b607a9f5e100f7927d7a069bc36693679cff52b0aaeb8ad3919a859d73dcf724cd13c83226bcbe92c13063c256d853eb1da47ce28a3887264277a32e95289640e1545b7495104d677e0b2428d8cf6a68a7df3abe6d11941f0c22dcaeff41825ba4edcfa930ba4de63246c9d95fd0852245040920793fa62f926625b751bc1850e12f722bf66e0735990b12a1a76bf91e1ffe28457b36d3c168b6eb96a7b6a9001f4057888272e8e2a3b7fe9a51b4e5be26c655a04745f0de3514eaea13804108cb79600edb6cae670765b609a928be12e9818660897c61378b1fde106ff430147543d9bb4c60c093e8d363139d98287debf241fbc").unwrap(),
        ];

        let ms_str = format!("or_d(pk_shr({}),pk_shr({}))", key_a, key_b);
        let ms = Tapscript::from_str(&ms_str).unwrap();

        let key_b_bytes = hex::decode(key_b).unwrap();
        sig.push(vec![2]);
        sig.push(vec![0xff]);
        let mut signatures = HashMap::new();
        signatures.insert(key_b_bytes, sig);

        let witness = ms.satisfy(signatures).expect("Failed to satisfy");

        let secp = Secp256k1::verification_only();
        let leaf = ms.encode();
        let builder = TaprootBuilder::new().add_leaf(0, leaf.clone()).unwrap();
        let internal_key = XOnlyPublicKey::from_str("50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0").unwrap();
        let spend_info = builder.finalize(&secp, internal_key).unwrap();
        let empty_script_sig = Script::new();
        let spk = elements::Script::new_v1_p2tr(&secp, internal_key, spend_info.merkle_root());
        let control_block = spend_info.control_block(&(leaf.clone(), LeafVersion::from_u8(0xc4).unwrap()))
            .expect("Failed to create control block");

        let mut taproot_witness = witness.clone();
        taproot_witness.push(leaf.into_bytes()); 
        taproot_witness.push(control_block.serialize());

        // hash: 52a6a2f1bc8acb6372fc7fe144ae04cd48594ae5f45aa11a5f5cd0ffecc68e7b
        let tx = elements::Transaction {
            version: 2,
            lock_time: elements::LockTime::ZERO,
            input: vec![elements::TxIn::default()],
            output: vec![],
        };

        let dummy_txout = TxOut {
            asset: elements::confidential::Asset::default(), 
            value: elements::confidential::Value::default(),
            nonce: elements::confidential::Nonce::default(),
            script_pubkey: spk.clone(),
            witness: elements::TxOutWitness::default()
        };

        let spent_utxos: Vec<elements::TxOut> = vec![dummy_txout];
        let txenv = TxEnv::new(&tx, &spent_utxos, 0).unwrap();

        let interpreter = Interpreter::from_txdata(
            &spk,
            &empty_script_sig,
            &taproot_witness,
            Sequence::MAX,
            LockTime::ZERO,
        ).expect("Failed to initialize interpreter");

        let mut satisfied_keys = Vec::new();
        
        for constraint_result in interpreter.iter(&secp, &txenv, BlockHash::all_zeros()) {
            let constraint = constraint_result.expect("Interpreter hit a script error");
            
            if let SatisfiedConstraint::ShrincsPublicKey { pk, sig } = constraint {
                satisfied_keys.push(pk);
                assert_eq!(sig.len(), 2857);
            }
        }

        assert_eq!(satisfied_keys.len(), 1);
        assert_eq!(hex::encode(&satisfied_keys[0]), key_b);
    }

    #[test]
    fn test_interpreter_multishrincs() {
        let key_a = "c1df2f9fb6d83b72d1f86ce437cba3d787e72eb15fa6d02f4d970d1fb68af392";
        let key_b = "fe274289268819e7eb1f03c1c09865466832c44b739a8df2425093c6065f1db5";
        let key_c = "17b08d04745dc8100b032b1aa1923f3c479c1f0c219638814060f3a82255b3fd";

        let mut sig_b = vec![
            hex::decode("3be82185d69c2d35279b2ed5b4d40973").unwrap(),
            hex::decode("2c8290ac0d6ec884de4ca4ccb8520806ca764568897e0474b345ba8dbef2d679000002cb408fdcf7def45fb65d306ee91cfd455c944517ba04f2847569f28264517422b28df7d0371bddbb34a031d07284b5f6eb9e6e45a7b95f06c7c9797ca41c71abfd1088ff0c0d0a7f54c0f72c6f96fab11061f3a5e995412ec5d61080b568912131fb3c0bbf852bee1b8fe4e71e82421149cb348729e7d40ebc03ce7dc4977bea38f9d61c8608bfbd91d2af9ad9e461f0aacd780e936089a4d956503150bec9546cdcea76ab46d508f6c90b648a4cc999be11702c64be0f20d73fac88fb6cf45a6a667231d057cfdcfdb790265a3034a7d4f9bb9eca743958395ff997bb07808f814ca0525192adedf5f184b195caff044182ebafa297edbd81f8241ac3e3fdb3c6").unwrap(),
            hex::decode("95422d32956eebce05018ea8d7a755c6").unwrap(),
            hex::decode("77daa1bb784d5860d249e285b862df3d").unwrap(),
            hex::decode("fa2d38bb33e228ec88e8fbfa6b60ffec").unwrap(),
            hex::decode("075a32a44d44b5edec757729e75832fb").unwrap(),
            hex::decode("25906fa984c15199c5e07d01d8ae54a0").unwrap(),
        ];

        let mut sig_c = vec![
            hex::decode("54b4784bb4ce8cb240ff6a318db1e652").unwrap(),
            hex::decode("f6ed0827fedaad9620a4bb58c5942fe9f682f69f902bfd4f25a7ecfda9af762a000003634f438701f28ec7a4913b2a4f29ad008ad7d76c5615c4e67915f1c3a965fe0589b863352b53832aeb8c8522311ba23c5458ca757d5bd879e2741e22d1ea8707a7d721a435ea8d87cbefb18079141fc4ed5b70ebc7e8729f05f3a61b04d48c84ddd844ebb7c7a62782815a8904c2289c8230f3451f1682a0b76d541c8bbdd1ffce39ced07a805015087e732cd717d4f1b8726f082c23e6eb457193b4b7f2e1a6eb81c8ea476c7843bc355d69a4a9a0f001f90a84f494a77b39b150d0eb7a7fb5aedf0341a8496753b7c5a783b94f7515e486a109b80e1fa60b2467fe4b3fc66022699c04c60e37c872871d667422b8fdad96b3e452129d24e8302ea0d37a8be535").unwrap(),
            hex::decode("5998e038ebe01e766386c88e23dd8cea").unwrap(),
            hex::decode("598cf94ead78290a4186c170429dd785").unwrap(),
            hex::decode("24e54b3a314e151c55adc46348183b3c").unwrap(),
            hex::decode("c4abd715fd1e3a5616f40d4e7d02d873").unwrap(),
            hex::decode("476d9a1dcea85c6c5155987887c7ff1c").unwrap(),
            hex::decode("5aaaa2787726f21cda85d52c57d5f18e").unwrap(),
            hex::decode("a693fed1f6d772450db85c9f8383f50c").unwrap(),
        ];

        let ms_str = format!("multi_shr(2,{},{},{})", key_a, key_b, key_c);
        let ms = Tapscript::from_str(&ms_str).unwrap();

        // sighash: 2080d926e0ca91f40344e60ac0dcfe356295f772cb4cdc4173a7f49c100c345e
        let key_b_bytes = hex::decode(key_b).unwrap();
        sig_b.push(vec![2]);
        sig_b.push(vec![5]);

        // sighash: 9a4eab98eb73ffd63b787e3f9a70fe4a66b1131c289ccfb622d6c0000d6dc63c
        let key_c_bytes = hex::decode(key_c).unwrap();
        sig_c.push(vec![1]);
        sig_c.push(vec![7]);

        let mut signatures = HashMap::new();
        signatures.insert(key_b_bytes, sig_b);
        signatures.insert(key_c_bytes, sig_c);

        let witness = ms.satisfy(signatures).expect("Failed to satisfy");

        let secp = Secp256k1::verification_only();
        let leaf = ms.encode();
        let builder = TaprootBuilder::new().add_leaf(0, leaf.clone()).unwrap();
        let internal_key = XOnlyPublicKey::from_str("50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0").unwrap();
        let spend_info = builder.finalize(&secp, internal_key).unwrap();
        let empty_script_sig = Script::new();
        let spk = elements::Script::new_v1_p2tr(&secp, internal_key, spend_info.merkle_root());
        let control_block = spend_info.control_block(&(leaf.clone(), LeafVersion::from_u8(0xc4).unwrap()))
            .expect("Failed to create control block");

        let mut taproot_witness = witness.clone();
        taproot_witness.push(leaf.into_bytes()); 
        taproot_witness.push(control_block.serialize());

        // hash: 52a6a2f1bc8acb6372fc7fe144ae04cd48594ae5f45aa11a5f5cd0ffecc68e7b
        let tx = elements::Transaction {
            version: 2,
            lock_time: elements::LockTime::ZERO,
            input: vec![elements::TxIn::default()],
            output: vec![],
        };

        let dummy_txout = TxOut {
            asset: elements::confidential::Asset::default(), 
            value: elements::confidential::Value::default(),
            nonce: elements::confidential::Nonce::default(),
            script_pubkey: spk.clone(),
            witness: elements::TxOutWitness::default()
        };

        let spent_utxos: Vec<elements::TxOut> = vec![dummy_txout];
        let txenv = TxEnv::new(&tx, &spent_utxos, 0).unwrap();

        let interpreter = Interpreter::from_txdata(
            &spk,
            &empty_script_sig,
            &taproot_witness,
            Sequence::MAX,
            LockTime::ZERO,
        ).expect("Failed to initialize interpreter");

        let mut satisfied_keys = Vec::new();
        
        for constraint_result in interpreter.iter(&secp, &txenv, BlockHash::all_zeros()) {
            let constraint = constraint_result.expect("Interpreter hit a script error");
            
            if let SatisfiedConstraint::ShrincsPublicKey { pk, sig } = constraint {
                satisfied_keys.push(pk);

                if satisfied_keys.len() == 1 {
                    assert_eq!(sig.len(), 389);
                } else {
                    assert_eq!(sig.len(), 421);   
                }
            }
        }

        assert_eq!(satisfied_keys.len(), 2);
        assert_eq!(hex::encode(&satisfied_keys[0]), key_b);
        assert_eq!(hex::encode(&satisfied_keys[1]), key_c);
    }
}
