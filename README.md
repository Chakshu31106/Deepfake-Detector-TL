# Deepfake Detector: Image & Video Analyzer

 **Chakshu (25114021)** - Proposed approach

> A system that doesn't just say "fake" but shows *how sure it is*, *where in the video* it suspects manipulation, and *which part of the face* drove that decision.

## The problem

AI-generated faces and manipulated videos are now easy to produce, and most simple detectors only give a single score with no explanation. Detectors are also known to break when the fake comes from a generator they weren't trained on. This project treats detection as an engineering and evaluation problem, not just a model call.

## The core idea

Build detection as a chain of small, swappable stages, then compare two independent models on the same faces. Where they agree, the verdict is stronger. Where they disagree, the app says so instead of hiding it.

```
 image / short video
        |
        v
 [ Sample frames ]  ->  [ Detect faces ]  ->  [ Crop + pad ]
                                                   |
                                  +----------------+----------------+
                                  v                                 v
                           [ Model A ]                       [ Model B ]
                                  |                                 |
                                  +----------------+----------------+
                                                   v
                              [ Aggregate scores over time ]
                                                   |
                                                   v
                     verdict + confidence + timeline + Grad-CAM heatmap
```

## Stage by stage

| Stage | What happens | Tool | Why this choice |
|---|---|---|---|
| Frame sampling | Evenly spaced frames across the clip | OpenCV | Covers the whole video cheaply, so CPU hosting stays possible |
| Face detection | Find every face, keep padded crops | MediaPipe Tasks API (BlazeFace) | Fast and supported; the old `mp.solutions` API is removed in current releases |
| Classification | Score each crop as Real or AI-Manipulated | Two pre-trained HuggingFace models | No training from scratch; two models allow cross-checking |
| Aggregation | Combine per-frame scores into one video score | Mean, median, top-k mean | One bad frame shouldn't decide the verdict; I'll compare the three |
| Explanation | Heatmap over the face crop | Grad-CAM | Shows what the model relied on |
| Interface | Upload, results, charts | Streamlit, deployed on HuggingFace Spaces | Free, shareable demo |

## What makes this different from a basic wrapper

- **Models are chosen by testing, not by reading model cards.** I'll shortlist 3 to 4 candidates from the HuggingFace Hub, run them on real faces, older fakes and modern diffusion-generated faces, and keep the two that hold up best.
- **Disagreement is a feature.** If Model A says Fake and Model B says Real, the app flags it as uncertain.
- **Videos get a timeline.** A frame-vs-fake-probability chart highlights the most suspicious moments instead of hiding them in one average.
- **Failures are reported.** The write-up covers where the detectors break (pose, lighting, compression, generation method), not only where they work.
- **Stretch:** fine-tune a small backbone (EfficientNet-B0) on Colab and compare it against the pre-trained models.

## How I'll measure success

- Accuracy, precision, recall and ROC-AUC, at frame level and video level
- Confusion matrix on a Kaggle deepfake subset
- A cross-dataset test (a second dataset or modern AI-generated faces) to measure the generalization gap
- Comparison of aggregation methods and of single-model vs. two-model verdicts

Datasets stay out of the repo. FaceForensics++ and Celeb-DF are used only if access is approved.

## What the user will see

Upload an image or a short video, and get bounding boxes on each face, a Real/Fake confidence from both models, a "models disagree" warning when relevant, the video timeline, and a heatmap over the face.
