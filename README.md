# UAV Object Recognition with CLIP + LoRA

A practical model-adaptation project applying **Low-Rank Adaptation
(LoRA)** to pretrained **CLIP ViT-B/32** for object classification in
aerial/drone imagery. The project uses object crops from
**VisDrone2019-DET** and evaluates whether adapting CLIP's vision
encoder improves recognition in the aerial domain.

> **Status:** Initial training and validation evaluation are complete.
> Treat the metrics as preliminary until source-image split integrity
> and fresh-runtime adapter reload checks have been completed (see
> [Validation and limitations](#validation-and-limitations)).

## Results at a glance

  Metric          Zero-shot CLIP   CLIP + LoRA            Absolute change
  ------------- ---------------- ------------- --------------------------
  Accuracy                56.69%    **71.52%**   +14.84 percentage points
  Macro-F1                 0.350     **0.601**                     +0.252
  Weighted-F1              0.565     **0.738**                     +0.173

The largest reported class-level F1 gains were for `people`, `tricycle`,
`pedestrian`, `motor`, `bicycle`, and `awning-tricycle`.


### Dataset


![dataset](images/vis_drone_dataset.png)

### Cropped images from dataset
![dataset new](images/cropped_images.png)

## Project overview

-   **Base model:** `openai/clip-vit-base-patch32`
-   **Dataset:** VisDrone2019-DET object crops
-   **Task:** 10-class aerial object image classification
-   **Adaptation:** PEFT LoRA
-   **Frameworks:** Python, PyTorch, Hugging Face Transformers, Hugging
    Face PEFT
-   **Environment:** Google Colab with NVIDIA Tesla T4 GPU

Target classes: `car`, `pedestrian`, `van`, `motor`, `truck`, `people`,
`bicycle`, `bus`, `tricycle`, `awning-tricycle`.

## Method

### 1. Zero-shot CLIP baseline

Evaluated pretrained CLIP using text prompts describing each target
class in an aerial/drone-image context, for example:

-   "An aerial drone photograph of a car."
-   "An aerial drone photograph of a pedestrian."

Image and text embeddings were compared to predict the most relevant
class.

### 2. LoRA adaptation

Added LoRA adapters to the **query (`q_proj`) and value (`v_proj`)
projections** in the CLIP vision transformer's self-attention layers.

  Configuration                                                       Value
  --------------------------- ---------------------------------------------
  LoRA rank (`r`)                                                         8
  LoRA alpha                                                             16
  LoRA dropout                                                          0.1
  Target modules                Vision encoder attention `q_proj`, `v_proj`
  Trainable parameters                                              294,912
  Total model parameters                                        151,572,225
  Trainable parameter ratio                                         0.1946%

The text encoder and all non-adapted model parameters were kept frozen.
This adapted the visual representation without fine-tuning the entire
model.

### 3. Training strategy

-   Class-balanced sampling using inverse-frequency sample weights.
-   20,000 sampled examples per epoch; batch size 32.
-   Three training epochs.
-   AdamW optimizer; learning rate `1e-4`; weight decay `0.01`.
-   FP16 mixed precision with gradient scaling.
-   Custom multi-positive contrastive objective with image-to-text and
    text-to-image loss terms. Samples with the same class label were
    treated as positives within a batch.

Reported training loss:

  Epoch       Loss
  ------- --------
  1         0.8948
  2         0.6004
  3         0.5302

### 4. Evaluation

The zero-shot baseline and LoRA-adapted model were evaluated on the
validation crop set using accuracy, macro-F1, weighted-F1, and per-class
F1.

  Class               Zero-shot F1      LoRA F1
  ----------------- -------------- ------------
  people                    0.2397   **0.7465**
  tricycle                  0.1120   **0.5288**
  pedestrian                0.5228   **0.8407**
  motor                     0.4104   **0.7058**
  bicycle                   0.3457   **0.6277**
  awning-tricycle           0.0216   **0.3036**
  truck                     0.3412   **0.4824**
  bus                       0.3494   **0.4857**
  van                       0.3692   **0.4725**
  car                       0.7853   **0.8192**

## Qualitative examples


### Performance comparison


![Baseline vs. LoRA performance](images/lora_vs_base.png)


## What this project demonstrates

-   Using a pretrained vision-language model (CLIP).
-   Inspecting transformer vision-encoder attention modules.
-   Applying parameter-efficient fine-tuning with PEFT and LoRA.
-   Designing a multi-positive image-text contrastive objective.
-   Addressing class imbalance with weighted sampling.
-   Comparing zero-shot and adapted model performance.
-   Exporting and reloading adapter-based model artifacts.


## Future work

-   Verify source-image-level train/validation separation and evaluate
    on an independent test split.
-   Compare LoRA ranks and target-module configurations.
-   Track validation metrics after each epoch and tune training
    duration.
-   Compare prompt templates and text-side adaptation strategies.
-   Extend the pipeline from crop classification to detection or
    open-vocabulary localization.
-   Explore combinations with Grounding DINO or Segment Anything for
    downstream UAV perception.

## Acknowledgements

-   OpenAI CLIP: `openai/clip-vit-base-patch32`
-   VisDrone2019-DET dataset
-   Hugging Face Transformers and PEFT


