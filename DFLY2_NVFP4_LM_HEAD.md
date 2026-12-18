# Experimental draft projection for Qwen4

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai) share equal credit.

A 2048-wide Q8_0 output head costs 540,344,320 weight bytes per full scan at vocabulary size 248320. A full NVFP4 scan trades additional resident memory for lower read traffic. The packed copy belongs to the drafter. The verifier retains its original weights.

Use `--exp dfly2_nvfp4_head=1 --exp dfly2_nvfp4_lm_head=1` with plain Q8_0 and the shortlist disabled. The runner packs once, reuses the head workspace on the same stream and rejects an incompatible layout or insufficient scratch. The default stays off. Inspect `DFLY2_NVFP4_LM_HEAD projected` against total projections and require zero shortlist calls.

Qualify target logits, greedy output and acceptance independently before timing. Compare plain Q8_0, screened Q8_0 and NVFP4 with identical clip settings. Record matched DFlash2, tokens per round, decode and wall throughput. Quantization can change draft picks.

## INT4 comparison

Use `--exp dfly2_nvfp4_head=1 --exp dfly2_q4_lm_head=1` for Q4_0 weights with the native Q8_1 activation path. Leave the screen and NVFP4 LM head off. The activation format here differs from TensorFold W4A16.

The packer chooses the first signed maximum in each 32-weight Q8_0 block and stores a half-precision scale plus 16 bytes of paired nibbles. It runs once at initialization. The additional resident copy occupies 286,064,640 bytes for 248320 by 2048. Require `DFLY2_Q4_LM_HEAD projected` equal to all draft projections and zero screened or NVFP4 output projections.
