# ASTRA Native checkpoint deployment

ASTRA Native is an independently implemented model architecture. It is **not inference-ready until a real checkpoint has been trained and installed**. Do not create placeholder weights or mark random initialization as a trained model.

## Required artifacts

The checkpoint directory must contain:

- `config.json`
- `model.pt`
- `checkpoint_manifest.json`
- `astra_bpe.json` when the manifest declares the `astra_bpe` tokenizer

The runtime verifies the manifest and SHA-256 hashes before loading weights.

## Configure the directory

Set `ASTRA_NATIVE_MODEL_DIR` to the absolute directory containing those artifacts. The training script uses the same variable as its default output directory:

```bash
export ASTRA_NATIVE_MODEL_DIR=/absolute/path/to/astra-native
python backend/scripts/train_astra_native.py --corpus /absolute/path/to/prepared-corpus
```

Run the corpus preparation and quality audit workflow first. Training requires a rights-attested, approved prepared corpus; see the corpus preparation and audit scripts in `backend/scripts`.

## Render deployment

The preview service currently runs on Render's free plan. Its ordinary filesystem is ephemeral; files written during a deploy or runtime must not be treated as durable model storage. The free service does not provide a persistent disk mount.

To run ASTRA Native on Render, use a service/storage arrangement that can durably provide the checkpoint directory, then set `ASTRA_NATIVE_MODEL_DIR` to that mounted path and redeploy. Do not put private training data or credentials in the Git repository. Do not upload model weights through an unauthenticated endpoint.

## Verify readiness

After installing the trained checkpoint and deploying:

1. Open the authenticated Model Hub.
2. Confirm ASTRA Native reports `checkpoint_present`.
3. Send a prompt and verify a non-empty response from the native inference path.
4. Review runtime failure telemetry if loading or inference fails.

A successful deploy alone does not mean the model is trained or ready.
