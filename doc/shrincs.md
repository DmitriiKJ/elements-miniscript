# SHRINCS

This document describes the usage of `OP_SHRINCS` and `OP_SHRINCSADD` within the Miniscript context, along with their current limits and architectural constraints.

Before diving into the Miniscript integration, it is highly recommended to read the foundational documentation:
- [**SHRINCS Specification**](https://github.com/BlockstreamResearch/shrincs-simplicity-verifier/blob/main/docs/shrincs_spec/main.pdf) — details about the underlying post-quantum signature algorithm.
- [**Elements Opcodes Documentation**](https://github.com/DmitriiKJ/elements/blob/feature/shrincs_blocksign/doc/shrincs-opcodes.md) — explains how these opcodes are implemented at the C++ nodes.

## Usage

To work with SHRINCS signature opcodes, you can use two Miniscript fragments:

```pk_shr(HexPk)``` - converted into 
```text
<HexPk> OP_SHRINCS
```
- Pushes `TRUE` or `FALSE` onto stack.
- `HexPk` must be exactly 32 bytes in length.

```multi_shr(k, HexPk1, HexPk2, ..., HexPkn)``` - converted into
```text
<HexPk1> OP_SHRINCS (<HexPk_i> OP_SHRINCSADD)*(n-1) <k> NUMEQUAL
```
- The threshold `k` must be less than or equal to `n` (k <= n).
- Each key must be exactly 32 bytes in length.

> **Note:** Due to the **Nullfail** rule, the only way for `OP_SHRINCS` to return `False`, and for `OP_SHRINCSADD` to leave the counter unchanged, is if an empty signature (OP_0) is provided. Any other invalid signature will cause the entire script to fail.

## Limits

Miniscript ensures that the witness in each script execution path satisfies the consensus and standardness limits of the spending type:

- **SegWit v0 (P2WSH):** Maximum 100 witness elements.
- **Taproot (Tapscript):** Maximum 1000 witness elements.

Because SHRINCS signatures must be divided into smaller parts to bypass the `MAX_SCRIPT_ELEMENT_SIZE` (520 bytes) limit, a single stateful signature with state = 158/159 requires up to **145 stack elements**.

Therefore, SHRINCS signatures can only be used in **Taproot**. Even then, the maximum number of signatures allowed in a single execution path (e.g., inside a multi_shr or or_d tree) is limited to 6 (145 * 6 = 870 elements).

Ways to solve it:

- Combine multiple merkle path elements into a single witness element. For example, packing 5 elemetns into one element could reduce the required witness elements to ~33 per signature.

- In most use cases, small state or stateless signatures are used, so we can limit signature state to 30 (for example) in miniscript, without changing elements opcodes or specification (which allows up to 142).