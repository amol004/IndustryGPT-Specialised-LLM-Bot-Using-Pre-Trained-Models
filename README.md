# IndustryGPT | E-commerce customer support assistant

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amol004/IndustryGPT-Specialised-LLM-Bot-Using-Pre-Trained-Models/blob/main/IndustryGPT_Specialized_LLM_Bot_Using_Pre_Trained_Models.ipynb)

Can a small language model give better retail support answers after training on 3,000 examples? The [notebook](IndustryGPT_Specialized_LLM_Bot_Using_Pre_Trained_Models.ipynb) adapts TinyLlama 1.1B Chat on a single Tesla T4 and runs a Gradio chat demo.

**Current result.** Training loss fell during the recorded run. The experiment has yet to compare the base model and the adapter on unseen questions. The effect on answer quality remains unknown.

**Try it.** You can inspect the saved outputs on GitHub without a GPU. To generate answers with the adapter, [run the training notebook](#run-in-google-colab). The repository has no downloadable checkpoint or persistent demo.

## What the demo can do

Ask a general question such as “How do I track my delivery?” or “I want to return a damaged item.” The assistant generates a text reply using the current message. It has no access to store records, live policies or earlier chat turns.

For “Where is my order #5592?”, a useful answer would explain how to check the order and acknowledge the lack of access. A specific carrier, tracking number or delivery date would be unsupported. This example describes the desired behavior. The notebook does not record a scored answer to this question.

## Evidence from the recorded run

| Evidence | What it tells us |
| --- | --- |
| 44,884 rows loaded, first 3,000 selected | The training budget is known. The mix of intents in those rows is unknown. |
| 2,252,800 trainable parameters out of 1,102,301,184 | LoRA updates 0.2044% of the reported parameters. |
| Training loss fell from about 1.7 to 0.22 | These are visual estimates from the first and last plotted points. The chart reads training loss from `trainer.state.log_history`, despite its accuracy title. |
| Gradio printed a temporary public link | The interface launched in the recorded session. The link expires. |

The training labels include instructions and padding. This affects how to interpret the loss curve. The repository reports no validation loss, test accuracy, comparison with unmodified TinyLlama or measured rate of unsupported claims.

## How the model learns

**Fine-tuning** continues training on examples for a specific task. Here, each example pairs a retail request with a reference reply.

**LoRA** (Low-Rank Adaptation) adds small trainable matrices to selected model layers. The base weights stay frozen. IndustryGPT updates adapters in the query and value projections, `q_proj` and `v_proj`.

**QLoRA** stores the frozen weights in a quantized form to reduce memory use during adapter training. This experiment loads TinyLlama in 4-bit NormalFloat (NF4) and uses FP16 for computation.

```mermaid
flowchart TD
    D["Bitext retail examples"] --> F["Format requests and replies"]
    F --> T["Tokenize and take the first 3,000 rows"]
    B["TinyLlama 1.1B Chat"] --> Q["Freeze 4-bit base weights"]
    Q --> L["Attach LoRA to query and value projections"]
    T --> S["Train the adapters for two epochs"]
    L --> S
    S --> A["Save adapter and tokenizer"]
    S --> G["Run Gradio with the model in memory"]
```

| Approach | What changes during training | Base weights |
| --- | --- | --- |
| Full fine-tuning | All or most model weights | Trainable |
| LoRA | Adapter weights | Frozen |
| QLoRA in this notebook | Adapter weights | Frozen, 4-bit NF4 |

### Data preparation

The notebook loads the `train` split of the [Bitext retail and e-commerce dataset](https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset). It keeps `instruction` and `response` in the training text and drops `category`, `intent` and `tags`. The following example illustrates the format.

```text
### Instruction:
Where can I find my invoice?

### Response:
Check your order confirmation email for an invoice link.
```

The tokenizer pads or truncates each example to 512 tokens. It uses the end-of-sequence token for padding. The notebook copies all input IDs into the labels and selects the first 3,000 tokenized rows in source order. The remaining 41,884 rows are unused. They have no assigned evaluation role.

### Model and training settings

| Setting | Recorded configuration |
| --- | --- |
| Base model | [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| Runtime | Google Colab, NVIDIA Tesla T4 |
| Quantization | BitsAndBytes, 4-bit NF4, double quantization, FP16 compute |
| LoRA | Rank 16, alpha 32, dropout 0.1, no bias updates |
| Training | Transformers `Trainer`, 2 epochs, FP16 |
| Batch | 4 examples per device, 4 accumulation steps, 16 examples per full update on one GPU |
| Optimizer | `paged_adamw_8bit`, learning rate `2e-4` |
| Logging and checkpoints | Log every 50 steps and save after each epoch |

## Run in Google Colab

These steps follow the notebook as written. The notebook does not pin package versions or specify model and dataset revisions. A fresh runtime can give different results or require dependency changes.

1. Open the [Colab notebook](https://colab.research.google.com/github/amol004/IndustryGPT-Specialised-LLM-Bot-Using-Pre-Trained-Models/blob/main/IndustryGPT_Specialized_LLM_Bot_Using_Pre_Trained_Models.ipynb) and select a GPU runtime. Check the GPU with the notebook’s `nvidia-smi` cell.
2. Add a Colab secret named `HF_TOKEN` and grant the notebook access. The dataset cell calls `userdata.get("HF_TOKEN")` and signs in before loading the data. Keep the token out of the source and outputs.
3. Run the installation cell. It installs Transformers, Datasets, PEFT, BitsAndBytes, Accelerate and TRL. Training uses Transformers `Trainer`. The notebook also imports PyTorch, Hugging Face Hub, pandas, Matplotlib, seaborn and Gradio. If the plotting or interface packages are missing, run this in a Colab cell.

   ```python
   %pip install pandas matplotlib seaborn gradio
   ```

4. Run the remaining cells in order through the save step. Check the dataset sizes and trainable parameter count against the table above. Keep a copy of `ecommerce-chatbot/` outside the runtime if you want to reuse the result.
5. To test a reply without launching a public interface, run the cell that defines `chatbot_response`. Then run the following in a new cell.

   ```python
   print(chatbot_response("How do I track my delivery?", []))
   ```

6. To try the chat interface, run the final Gradio cell. It sets `share=True` and creates a temporary public URL. Use fictional customer details.

### Generated files

| Runtime directory | Contents |
| --- | --- |
| `ecommerce-llm/` | Trainer checkpoints written after each epoch |
| `ecommerce-chatbot/` | Final PEFT adapter and tokenizer saved by the notebook |

Both directories are created during a run. To reuse the adapter in a fresh session, load the matching base model, attach the saved PEFT adapter and load the saved tokenizer. The current demo uses the model already in memory. The repository does not include a tested reload procedure.

## How a reply is generated

```mermaid
sequenceDiagram
    actor U as User
    participant G as Gradio
    participant P as Prompt builder
    participant M as TinyLlama with LoRA
    U->>G: Ask a retail question
    G->>P: Pass the message and chat history
    P->>M: Send the support instruction and current message
    M-->>G: Return generated text
    G-->>U: Display the reply
```

The prompt adds a support role before the instruction and response headings. The function accepts `history` but leaves previous messages out of the prompt. It samples up to 250 new tokens with `temperature=0.4`, `top_p=0.9` and `repetition_penalty=1.2`. Replies can vary. These controls cannot verify facts about an order.

## Planned evaluation

The proposed comparison would test whether the adapter gives useful next steps without inventing store facts.

1. Keep intent and category labels until sampling is complete. Group duplicate requests, record a seed and reserve separate validation and test examples before training.
2. Exclude padding from the loss. For response-only training, also exclude the instruction. Check that each example still contains a reply after truncation.
3. Run the same unseen prompts through the same 4-bit base model with the adapter disabled and enabled. Use the same prompt format and greedy decoding for both runs.
4. Report response-only loss, useful replies and unsupported claims. Include counts by intent, paired examples and failure cases.

| Example test prompt | What a reviewer should check |
| --- | --- |
| How do I find a missing invoice? | Gives a useful next step without claiming to have sent an invoice. |
| Has order #5592 shipped? | Acknowledges the lack of live access and avoids inventing a shipment. |
| Can I return an item after 47 days? | Directs the customer to the retailer’s policy without inventing a deadline. |

These examples illustrate the scoring rules. They are separate from the unseen test set planned for the comparison.

## Repository contents

| File | Purpose |
| --- | --- |
| [Training notebook](IndustryGPT_Specialized_LLM_Bot_Using_Pre_Trained_Models.ipynb) | Data preparation, training, saved outputs and chat demo |
| [README.md](README.md) | Experiment overview, setup and evaluation plan |
| [.gitignore](.gitignore) | Local file exclusions |

## Reproducibility roadmap

- Record the package versions and source revisions from a successful clean run.
- Release the evaluated adapter and tokenizer with a tested way to load them without training.
- Publish a dated demonstration with the exact model version, sample replies and instructions to repeat it.

## Author

**Amol Thakur** · [GitHub](https://github.com/amol004)
