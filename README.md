# Decoder Transformer on JAX + TPU

This repository contains a single notebook, `training.ipynb`, that walks through the full pipeline for training and evaluating an autoregressive decoder-only Transformer for Korean text using JAX/Flax on TPU. The notebook handles data ingestion from public Hugging Face datasets, SentencePiece tokenizer training, memmap-based dataset preparation, model definition, TPU-friendly training, evaluation with cross-entropy/perplexity, and basic text generation.

## Notebook Workflow

1. **Environment setup**  
   The first cell installs Python dependencies (Flax, Optax, `pydantic-settings`, `datasets`, SentencePiece, etc.) and can be executed inside Google Colab with the runtime set to **TPU** (Runtime → Change runtime type → Hardware accelerator → TPU). The notebook targets JAX TPU wheels by default.

2. **Imports and plotting defaults**  
   All imports live in a single cell that also configures Matplotlib to use the Plus Jakarta Sans font, monochrome lines, and TPU-compatible rcParams. The cell downloads the font on the fly if it is not already present.

3. **Configuration**  
   - `TokenizerSettings`, `ModelSettings`, and `TrainSettings` are defined via Pydantic for centralized configuration (model width/depth, optimizer hyperparameters, evaluation cadence, validation split, etc.).  
   - Tweak these classes to experiment with model size, learning rate, batch size, validation fraction, and evaluation frequency.

4. **Data ingestion & preprocessing**  
   - `load_hf_text_column` pulls raw text from several Korean corpora (HAERAE-HUB/KOREAN-WEBTEXT-1B, HAERAE-HUB/KOREAN-SyntheticText-1.5B, and the Korean Wikipedia dump).  
   - Utilities handle additional CSV dialogue sources and chunk long passages into manageable segments without mixing dialogues.  
   - All chunks are serialized to `corpus.txt`, with histogram plots summarizing the chunk-length distribution (rendered in the monochrome style).

5. **Tokenizer training & encoding**  
   - A SentencePiece tokenizer (unigram, 16k vocab) is trained on `corpus.txt`.  
   - The tokenizer encodes the dataset into a fixed-length integer memmap (`encoded_int32.dat`) for efficient streaming during TPU training.

6. **Model architecture**  
   - Implements RMSNorm, multi-head self-attention, gated feed-forward, decoder blocks, and the overall `DecoderTransformer` in Flax.  
   - Initializes parameters, optimizer state (`optax.adamw`), and reports the total parameter count (~millions) before training begins.

7. **Training loop (TPU-ready)**  
   - Uses `jax.jit`-compiled training/eval steps to keep TPU utilization high.  
   - Splits the dataset into train/validation according to `TrainSettings.val_fraction`.  
   - Logs metrics every `log_every` steps, including cross-entropy, perplexity, and cumulative tokens processed.  
   - `evaluate_model_loss` periodically computes validation cross-entropy/perplexity (controlled by `eval_every`/`eval_batches`).  
   - A metrics DataFrame/plot visualizes training and validation loss vs. tokens, while also displaying a table with evaluation stats.

8. **Decoding & text generation**  
   - Provides a cached autoregressive `generate` function that runs with the trained parameters and tokenizer, demonstrating sample prompts at the end of the notebook.

## Running on Colab with TPU

1. Upload or open `training.ipynb` in Google Colab.  
2. Set the runtime to **TPU**.  
3. Run the first cell to install dependencies (this also installs the TPU-specific JAX wheel).  
4. Execute cells sequentially; the configuration/import cell automatically downloads the Plus Jakarta Sans font and sets plotting styles.  
5. Ensure your Hugging Face token (if required for private datasets) is available via the `HF_TOKEN` environment variable or by editing the cell that defines it.  
6. Proceed through data preparation, tokenizer training, encoding, model initialization, and the training/evaluation cells.  
7. Re-run the metrics cell to visualize training/validation curves, and the generation cells to sample outputs.

## Customization Tips

- **Datasets**: Replace or expand the data loading section (`load_hf_text_column`, `load_dialog_csv`) to plug in new corpora or personal datasets.  
- **Tokenizer**: Adjust `TokenizerSettings` (vocab size, model type) to suit different languages or capacities.  
- **Model capacity**: Modify `ModelSettings` to scale depth/width, then rerun initialization and parameter counting to verify the new size.  
- **Evaluation**: Tune `TrainSettings.eval_every`, `eval_batches`, and `val_fraction` to control validation frequency and cost. The evaluation table will automatically display cross-entropy, perplexity, and token counts per evaluation run.  
- **Styling**: The Matplotlib defaults already enforce monochrome plots and the desired font; if you change fonts, update the single import cell accordingly.

With these pieces in place, `training.ipynb` serves as a reproducible TPU-friendly workflow for experimenting with decoder-only Transformers in JAX/Flax. Enjoy training!
