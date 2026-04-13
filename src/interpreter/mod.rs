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
use elements::{
    self, secp256k1_zkp, sighash, EcdsaSighashType, LockTime, SchnorrSighashType, Sequence, Sighash,
};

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
            pubkey.as_ptr(),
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
    Shrincs([u8; 32], Vec<u8>),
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
                    let sighash = cache.legacy_sighash(
                        input_idx,
                        script_pubkey,
                        EcdsaSighashType::from_u32(*sig.last().unwrap() as u32),
                    );
                    *sighash.as_byte_array()
                } else if self.is_segwit_v0() {
                    let amt = match get_prevout(prevouts, input_idx) {
                        Some(txout) => txout.borrow().value,
                        None => return false,
                    };
                    let sighash = cache.segwitv0_sighash(
                        input_idx,
                        script_pubkey,
                        amt,
                        EcdsaSighashType::from_u32(*sig.last().unwrap() as u32),
                    );
                    *sighash.as_byte_array()
                } else if self.is_taproot_v1_script_spend() {
                    let tap_script = self.script_code.as_ref().expect(
                        "Internal Hack: Saving leaf script instead\
                        of script code for script spend",
                    );
                    let leaf_hash =
                        elements::sighash::ScriptPath::with_defaults(tap_script).leaf_hash();
                    let sighash = cache
                        .taproot_script_spend_signature_hash(
                            input_idx,
                            prevouts,
                            leaf_hash,
                            SchnorrSighashType::from_u8(*sig.last().unwrap()).unwrap(),
                            genesis_hash,
                        )
                        .unwrap();
                    *sighash.as_byte_array()
                } else {
                    return false;
                };

                println!("Message: {}", hex::encode(sighash_array));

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
    ShrincsPublicKey { pk: [u8; 32], sig: Vec<u8> },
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
                    return Some(
                        self.stack
                            .evaluate_after(LockTime::from(*n), self.lock_time),
                    );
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
                            10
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

                        let key_sig =
                            KeySigPair::Shrincs(*pk.as_array().unwrap(), full_sig.clone());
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
                    } else {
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
                                return Some(Err(Error::InvalidShrincsSignature(
                                    subs[node_state.n_evaluated].clone(),
                                )));
                            }

                            let mut sig_parts = vec![];

                            let parts_amount = if first_part[0] == 0xff {
                                10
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

                            let key_sig = KeySigPair::Shrincs(
                                *subs[node_state.n_evaluated].as_array().unwrap(),
                                full_sig.clone(),
                            );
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
                                return Some(Err(Error::InvalidShrincsSignature(
                                    subs[node_state.n_evaluated].clone(),
                                )));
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

    use bitcoin::hashes::{hash160, ripemd160, sha256, Hash};
    use bitcoin::{self, XOnlyPublicKey};
    use elements::secp256k1_zkp::{self, Secp256k1};
    use elements::taproot::{LeafVersion, TaprootBuilder};
    use elements::{BlockHash, Script, TxOut};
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
        let key_b = "d1b30d67cd1e9fa5203646c05b679da9c937d9bc6420aa5bec53d8df4764b1a1";

        let mut sig = vec![
            hex::decode("170dec85ca268b0154b9a099c9339ca9").unwrap(),
            hex::decode("5ba9adca028f40166f4fba80017232894d97f9a4faf9194c14e37b5e643e79cd").unwrap(),
            hex::decode("2b98371ca570be39862036323a1c032a2e5aad324391b873ea14b285388aab78f221324be4efd3fa5c19d6c65d522821dc3ec0f214293fd17517f56eb7fc3c7dadb6f3ef9137192075bc4733a8b1fd4e271538634ebe6f9918945fc7f3fb4b7c6a0483b744cb612e5a12e4c9c5c9825d002a7a21d0cd479fe9766a2f309e4d56939e26eb27647f8595d74bb2f40453f6b9fde0bb74fddf553fee04f343290e4608185644ef0791aaf1eadb0e838003cf1687917149aa5b52e7ccd424906240f3b2946e8565437fa5b40a8fbc5e48ec555392ff6565a74b3b174d8abb9cb22e0f6412826c5f6c94a21c7a19ac143e4eddfaf5c3a5d96452b95841aac77160fd09f4caf1e19113047a82aab5f089e5caf28634543557ca256133873cd7d9d69498ccd2bfd4a60adea102f1f5652c2e472c51ee4e7fceb57d0c4f621efb9ca218eb0bf576e95dc79264d72ee80e22a3640bcf33a1a9776884eda5c5154e31ac0858633b760c229110eb3537f25495951c55678d18cbc2cc895ba49463976731d585145e86ad").unwrap(),
            hex::decode("a7e703608531c21a3bdad626ebc42e0b5a998b213792d3417032b4e4d4cd9b245087df9f2232c1b303da46717f806ef54a77249a9f496494923745b853cd9c8bbd45525196bbc05a9a71713665817e94a4eefd404fa78914d6722e54a99c543c2122a1113eba265e6a0fc8b80fc2f0a0b588d725f9fe6e11b313a417449b6262af072df31a7aea5a6d09d7253adf548ff007bf8c79e44a355b60fd5c4e783be628c13dcb757740269bc5b05b50fb6e2ff9afa3e8c12f464fc7e411821e85fcb541e17204be8a6f13c4af33e88a7bdf9ffb4529ed85e56250d0abe0641b9ee7fbb14785aeac2cadfccf6e34cb985756f4b7eee6d9f5911977d585ad6ec691946852298635edf26e1eecd34236eb92426ccaa57efab31f4885c30f912254eb83ab157f08c237d6dd94b967ae4a0afb3d3a330391f9db3b2acb47a1d9783b79879de42ef651c289cd351b26baf17244bcd55a0a0b44c3d25c251688556a06a6f83a4996bf4e631ec0066b96b2a96ba3715347ee2917db81979cdcf45f074b2af68e6bb1f7eb").unwrap(),
            hex::decode("3518a61ce3be37bd87a171a55d8be36ee3f1b64b116ffbd0461304c5462fb212e03a6a1c38686cb776be9620d29d1b3e296e3ba687c65de7bdfe6a7ebae8bc3f60404b3bfc636beee5d7110d589c9c894ec42cd6bab1075313fba3f4b8e8177289c3bf10046ca976526e5522a423c64ebc2dc0a58111d56009aec72e27a2a4dbdc37a6fb1a3d7b78f78afce8002bbe5911970f809659b0b6d782c97b558805fc1bcb4346eab8dc72be591145ed665f55798de20d9078cc9782cdf66b2b5fe8c641369116dacf64befe931d4f9765bf72650967c6319c5d60d4a1b271419575278e7e1f36a9ff6abbf495b022f953f35e020c41bc89e881c6611041e2bd1db1a160535d9e26e4071f6cb332052a7f2d87fac0b003dcc571107a6c3b4d5e5021f283d4a7403e9eaca8e33663a696e7a45bb947d88eaa5200fb8e520abd28275a5751ec00ad8db7098e91c76a5065fb53786269b5f8f6d9720f49a0608a7fa30d08f8452b3888f28203e82563a7edbe73db43ddb88e4bf0f7abbc300071e0257d302ea56696").unwrap(),
            hex::decode("4cef5640c945a36b7ad544ef59172c24a5f2851d8b96609906d7e809711844eece591b36f0d48c0788d1cc9c5852ac3eb66a6af65853eabb3bb3c483ef2cf55da91a4baaa1c80d3131133e4ad32909a330db829b82ae411b3e50274d908f272655ec5effb9a329f8239a72a7d06c75d1c0fdd01dd3f0b0a36a36398a14cf7482f8c97a4014e5c1cf65af98cc77cb9de73d0053077924db406669989f11e063671a4c349b36bedc76c82bc3660b933410577f187321712edd682f67d74023ddd166a0c2fe64b78508e6faf3e70745ce6c2400210e8fd95ca38ca33a6ee7fdef9c3b3aad7d01583c9f2dc141efd35e60da9ad949a67da43c540ce876fd6968814facfb375f7c32265ae19127e038aa6b562005efa99d0c0c525f5cabf5c231f93b0a619c7e3d330294cb1763151f4f63d1157309d6ad48a2a36a99c9b20c7f74ced3b8d7e6b90139def8ad6b4403937f7f265efdeeebcb291f192d7700031ef44d4da5fd92c6d567bdd7d772ce5da95646333e47ee078bcef586c63127728bf91fe0b36aca").unwrap(),
            hex::decode("89f51a213f1485df5132b05a408f6ed4c3db1c1ffa2cbb8aea734b82b4bb6efd000000a2298e828ac9e1468368f9390bb649e038e430d874fb24e0bb4568f0b973585c96abd062700bd7aa00c7ea43188199251bf62efc03f2697220fc22e5e46a35dc491d0313e4628fb98709927dec1b580b62f1c9d10fcca7a502a68e86a4af37d61d4af37844c5f8a02061a1b9918cccb09b48c3c0e52032ec198c2692cba14e7be68b2a97288d7610f2a24bae6a3da9d46417207e7ba2b99232bd32d54f955e93c890b7bc9136ed1fb4d0fa65013295263c9d46e8938e8e440ac6f0c1c074e14f09c24af4a5f58bbb13bb286bc13d81697dec2733280f761d25cc6cfbbee3b64745127c60b04535d8c55e85f1869de1b3998c6a90de14f175bf9f98a14d3919826fe20c0e6b2c8ff5aacd826f9be4d97f9f2fa8fd8b5a5c7c302d28ab1138e6c3cbef0af3cba8b042bca7d1fa64647f5aefba268a968aebda44fc432842511fb55392e2d00ad72c3b3b9920bcb42649725897ee2f5c6bac5cf115374d76e504445fdb1f6b105bb43968645f9363080acd9aefbee57435a93180494db43b5386f87aec9335c935f70969664b07185f2756690c4f48df26a234d2b877fc3ee90bdc37312d7e1b8889df0e5fa7e5e6c24250ffcf169299b28841e5a5c8dd886fac46b9").unwrap(),
            hex::decode("5aea352960a6b05a39e4e62135ae423bdd9c8e59a5291ab8f2ea499d06c47ef50000001056e3af4161f0bdefb2bad915f179e698c057364bac9f721fae638111e3cb4eba69e19f06a47db979d83745e16d4db797ff8eef3a14bb8e7218af0dc674fc2c3fed9b47ec4b1b43ac8fcbc9569667531f87b63de99317f963ac092504630c8bb3b124fa042f71bb834aea882a311e7ab31a08567b093d510355ca00c952907035a396aa3f9e06bda152ada3f1e815680cfa7673dbbae227ebe519366ad0a9435a1d7b36eaf08bf24ca7bdb3656ccc631c8196dfeb8fe685145ae835b851b882a0a1c2714efa3c60351f28b76122e3ef603a33af547f4c77cf0bed4cfb4d393c6b817c40d83520e2f202bde2cb6ae12ab9db8320fd61013830ba98e43a19b099626e9b3e9934b898816fa78c2f1840dd5c20957e380cb346e7d9f689d3426129f7c50757ee53cae725bbda5704519ecaa3d52553675f6ef306633c5a04a1b54514ae7b370f293c2557d44fa3bf69240bfdf0d52be861148cc7da3a9ad07eeef0bb84b5fec07fe3d122b57747a1ea8a8f73e057d7951440519e643a8ab7ea2188f36d9a413c698285a49c2d8ccda50bee21dbfcb92b0c8081b82c87d75ba1d1347abf6001e873efe3777873a22bb001d6282df48e60aab44f11c554a92bb1f591d4").unwrap(),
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
        let internal_key = XOnlyPublicKey::from_str(
            "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0",
        )
        .unwrap();
        let spend_info = builder.finalize(&secp, internal_key).unwrap();
        let empty_script_sig = Script::new();
        let spk = elements::Script::new_v1_p2tr(&secp, internal_key, spend_info.merkle_root());
        let control_block = spend_info
            .control_block(&(leaf.clone(), LeafVersion::from_u8(0xc4).unwrap()))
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
            witness: elements::TxOutWitness::default(),
        };

        let spent_utxos: Vec<elements::TxOut> = vec![dummy_txout];
        let txenv = TxEnv::new(&tx, &spent_utxos, 0).unwrap();

        let interpreter = Interpreter::from_txdata(
            &spk,
            &empty_script_sig,
            &taproot_witness,
            Sequence::MAX,
            LockTime::ZERO,
        )
        .expect("Failed to initialize interpreter");

        let mut satisfied_keys = Vec::new();

        for constraint_result in interpreter.iter(&secp, &txenv, BlockHash::all_zeros()) {
            let constraint = constraint_result.expect("Interpreter hit a script error");

            if let SatisfiedConstraint::ShrincsPublicKey { pk, sig } = constraint {
                satisfied_keys.push(pk);
                assert_eq!(sig.len(), 2569);
            }
        }

        assert_eq!(satisfied_keys.len(), 1);
        assert_eq!(hex::encode(&satisfied_keys[0]), key_b);
    }

    #[test]
    fn test_interpreter_multishrincs() {
        let key_a = "c1df2f9fb6d83b72d1f86ce437cba3d787e72eb15fa6d02f4d970d1fb68af392";
        let key_b = "d1b30d67cd1e9fa5203646c05b679da9c937d9bc6420aa5bec53d8df4764b1a1";
        let key_c = "dc308ff7c457d6910586e0390f120e9eddf8221fa3033fd7c48eedda7f5e69bd";

        let mut sig_b = vec![
            hex::decode("e847fcced3369ec72fed59ec320b8a08").unwrap(),
            hex::decode("a2c57c449446152e7b455b859dc5bf1ee5aa5cf07225a6325cb3f294b7b4ddcf00000c6187ccb727987f2020d3cd0bd29007bf38775ceb0624e9d55e29e3ac2b7f59157f2d32f694bfaab046eb72a2bc230c5b51af0826ca69b97c330e5de85e35d661ce360c402e26271036b19482f222a2a92713e89c74fec22b8394a1771b0ae34c9319e02ffc1a8dc4a9bee5e5fd2d4222fe33a825e101ec64be46402aa661a0aa88931ec1a89fe834af547a3a7ad22b83c60fb069cc1542e78287352ed34e4faf5818e88ca9b3ee11875490c965a7f83511dbe111a2faebc4a546de3c0bdc88c20d55175427f8d2e49811380cf74b318b0bfa4752f04666b0da283bfda32aa8d6070f7466d9914a53cf1ea5b138bce9734814abdc9fdaa90f17c011c3a6ffebbe67").unwrap(),
            hex::decode("bf41fa4c6380bda394cba257c81bf243").unwrap(),
            hex::decode("e82861cae038cdd5c80d1dc86ce3a275").unwrap(),
            hex::decode("d203aeed798d77b7d6c481a7d35e8185").unwrap(),
            hex::decode("af87e3d175153a8e22d752635193ad15").unwrap(),
            hex::decode("e544c7b6491dde34bd0a49ddd6888ed8").unwrap(),
        ];

        let mut sig_c = vec![
            hex::decode("045d9955798b5d98073a85b993456058").unwrap(),
            hex::decode("c31bfe565c68fbcb796d9d9e1f9b670d827c63bccc89271723d98f7c790408fe000002c8e864627a60c7177b85e3fce236514681377c280782e2b2ac12a77cbe5eac3d15798422abcec46e920b6dc1bf47c3cedbbd2a8252bbc47cafacef92817a9f0f48e5dc51c34e2c1c0581766eec32f8b5a3b590cb823d201d1238fec71cba825a5c823f624b7947f459a8a3f124aad6c98e312a97488e11d80954a42b4b28dfd148cb2f17d7fab1cde682060090f369a5b0a156a371597b2576bba81b6fa2568b211e59fb414526c671264445e05fe1c509e157931a4dd88226fedbf62d62aba814e27bcca2dd89cc855ddc800a46ece129dab5a24ed677ca21908c46a23b9094c434ec69dbd1e38bbbc06728ea303754a381146c90802ee79a360d895fb70a8758").unwrap(),
            hex::decode("80187387867d3fdc8828d6dbe3c4267a").unwrap(),
            hex::decode("ec9ef502fb2e1f607495a9204f82cd5b").unwrap(),
            hex::decode("30e9e3a92acc952f758751e9b63cc6aa").unwrap(),
            hex::decode("a6c206747d4e413f41ef9b707e95e2d1").unwrap(),
            hex::decode("b3dfb17b196791e68ba09f7666aa037d").unwrap(),
            hex::decode("b6fae5624c343e0c11abd5871aba28ef").unwrap(),
            hex::decode("185b225857e408b573e933ce0c1809b7").unwrap(),
        ];

        let ms_str = format!("multi_shr(2,{},{},{})", key_a, key_b, key_c);
        let ms = Tapscript::from_str(&ms_str).unwrap();

        // sighash: 7bcca94347e06586da40042f79ee1f55f87b2a09724fc7411274791101d5f9ec
        let key_b_bytes = hex::decode(key_b).unwrap();
        sig_b.push(vec![2]);
        sig_b.push(vec![5]);

        // sighash: 47b3e70c3b348594004e904c8052c0e8617f212a23733e7a7e9db0738dbfc5ba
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
        let internal_key = XOnlyPublicKey::from_str(
            "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0",
        )
        .unwrap();
        let spend_info = builder.finalize(&secp, internal_key).unwrap();
        let empty_script_sig = Script::new();
        let spk = elements::Script::new_v1_p2tr(&secp, internal_key, spend_info.merkle_root());
        let control_block = spend_info
            .control_block(&(leaf.clone(), LeafVersion::from_u8(0xc4).unwrap()))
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
            witness: elements::TxOutWitness::default(),
        };

        let spent_utxos: Vec<elements::TxOut> = vec![dummy_txout];
        let txenv = TxEnv::new(&tx, &spent_utxos, 0).unwrap();

        let interpreter = Interpreter::from_txdata(
            &spk,
            &empty_script_sig,
            &taproot_witness,
            Sequence::MAX,
            LockTime::ZERO,
        )
        .expect("Failed to initialize interpreter");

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
