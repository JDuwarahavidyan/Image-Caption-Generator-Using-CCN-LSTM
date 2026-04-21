<!-- ============================================================ -->
<!-- 🌟 PROJECT HEADER -->
<!-- ============================================================ -->

<h1 align="center">
  <img src="https://raw.githubusercontent.com/github/explore/main/topics/python/python.png" width="60" height="60" alt="Python Logo">&nbsp;
  <img src="https://raw.githubusercontent.com/github/explore/main/topics/jupyter-notebook/jupyter-notebook.png" width="60" height="60" alt="Jupyter Logo">&nbsp;
  <img src="https://raw.githubusercontent.com/github/explore/main/topics/tensorflow/tensorflow.png" width="60" height="60" alt="TensorFlow Logo">
  <br><br>
  🖼️ <span style="color:#2F80ED">Image Caption Generator using Deep Learning</span> 🤖
</h1>

<h3 align="center">📸 Automatically Generating Descriptive Captions for Images using CNN-LSTM Architecture</h3>

<p align="center">
  <em>An intelligent image captioning system that bridges computer vision and natural language processing to generate meaningful textual descriptions for images.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-2.0+-orange?logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white">
  <img src="https://img.shields.io/badge/CNN-InceptionV3-brightgreen?logo=google&logoColor=white">
  <img src="https://img.shields.io/badge/LSTM-Sequence%20Modeling-yellow?logo=databricks&logoColor=white">
  <img src="https://img.shields.io/badge/License-MIT-blueviolet">
</p>

---

## ⚡ Introduction

Image caption generation stands at the fascinating intersection of **computer vision** and **natural language processing**, aiming to automatically generate meaningful textual descriptions for images. This technology has important applications in:

- 🔍 **Image Retrieval** – Search engines understanding visual content
- ♿ **Assistive Technologies** – Helping visually impaired users understand images
- 🛡️ **Content Moderation** – Automated monitoring of visual content
- 💬 **Human-Computer Interaction** – Enabling machines to communicate about visual scenes

This project implements an **image caption generator** using a **CNN-LSTM encoder-decoder architecture** trained on the **Flickr8k dataset**, combining InceptionV3 for feature extraction with LSTM for sequence generation.

<p align="center">
  <img src="images/img_intro.png" alt="Image Caption Generator Architecture" width="600">
</p>

---

## 📚 Literature Survey

Image captioning combines **computer vision** and **natural language processing** to automatically generate textual descriptions for images.

**Early Approaches:** Rule-based systems (**Kulkarni et al., 2013**) and retrieval-based methods (**Ordonez et al., 2011**) were limited in flexibility and generalization.

**Deep Learning Era:** **Vinyals et al. (2015)** introduced the encoder-decoder "Show and Tell" model using CNNs for image encoding and RNNs for caption generation, significantly improving performance.

**LSTM Networks:** To handle long-range dependencies, LSTM networks replaced traditional RNNs, providing better sequence modeling capabilities.

**Attention Mechanisms:** **Xu et al. (2015)** proposed "Show, Attend and Tell," enabling models to focus on specific image regions, though at higher computational cost.

**Why CNN-LSTM?** This project uses CNN-LSTM architecture for its optimal balance of accuracy, efficiency, and suitability for medium-sized datasets like Flickr8k.

---

## 📂 Dataset Description

This project utilizes the **Flickr8k dataset** – 8,000 images with 5 human-annotated captions each (40,000 total captions).

📊 **Dataset Source:** [Flickr8K Dataset on Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k/data)

### 📊 Dataset Statistics

- **Total Images:** 8,000 RGB images
- **Total Captions:** 40,000 (5 captions per image)
- **Caption Length:** 8-12 words average (max ~25 words)
- **Vocabulary Size:** ~8,500 unique words
- **Training Set:** 6,800 images (85%)
- **Validation Set:** 1,080 images (13.5%)
- **Test Set:** 120 images (1.5%)

The dataset contains diverse everyday scenes including people, animals, sports activities, landscapes, and outdoor environments, making it ideal for training CNN-LSTM architectures.

---

## 🧹 Data Preprocessing

### Key Steps:

1. **Text Cleaning** – Remove punctuation, digits, extra spaces; convert to lowercase
2. **Special Tokens** – Add `start` and `end` tokens to define sentence boundaries
3. **Tokenization** – Convert text to numerical sequences using Keras Tokenizer
4. **Feature Extraction** – Use pre-trained InceptionV3 to extract 2048-dimensional feature vectors
5. **Data Generator** – Create batches combining image features with partial caption sequences

**Caption Length Distribution:**

<p align="center">
  <img src="caption_model.png" alt="Caption Length Distribution" width="600">
</p>

Most captions contain 8-12 words. Since the longest captions contain 33 words, we selected a maximum sequence length of 34 and added one position for the end-of-sequence token to ensure complete caption representation.

---

## 🧠 Model Architecture

The model uses an **encoder-decoder architecture** with three main components:

<p align="center">
  <img src="images/model.gif" alt="Model Flow Diagram" width="700">
</p>

_The complete workflow: Image → InceptionV3 Feature Extraction → Image Encoder + Text Encoder → Decoder → Caption Generation_

---

### 🔍 Feature Extraction: InceptionV3

**InceptionV3** is a powerful convolutional neural network pre-trained on the ImageNet dataset, designed by Google for image classification tasks. For this project, we use InceptionV3 as a **feature extractor**:

- **Pre-trained weights** from ImageNet (1.2M images, 1000 classes)
- **Architecture:** 48 layers deep with inception modules
- **Output:** 2048-dimensional feature vector (from second-to-last layer)
- **Input size:** 299×299×3 RGB images
- **Advantage:** Captures high-level semantic visual features without training from scratch

By removing the final classification layer and using transfer learning, InceptionV3 efficiently encodes images into rich feature representations that our LSTM decoder can use to generate captions.

---

### 1. 🖼️ Image Encoder

- Input: 2048-dimensional InceptionV3 features
- Batch Normalization → Dense(256, ReLU) → Batch Normalization

### 2. 📝 Text Encoder

- Input: Padded caption sequences
- Embedding(vocab_size, 256) → LSTM(256)

### 3. 🎯 Decoder

- Fusion: Add([visual_features, caption_features])
- Dense(256, ReLU) → Dense(vocab_size, Softmax)

**Training:**

- Optimizer: Adam (lr=0.01 with exponential decay)
- Loss: Categorical Crossentropy
- Epochs: 15 with early stopping
- Batch Size: 270 (train), 150 (validation)

---

## 📊 Model Evaluation

The model is evaluated using **BLEU scores** comparing generated captions to reference captions:

| Method                | BLEU-1      | BLEU-2      |
| --------------------- | ----------- | ----------- |
| **Greedy Search**     | 0.54 - 0.62 | 0.35 - 0.45 |
| **Beam Search (K=3)** | 0.58 - 0.68 | 0.40 - 0.52 |

---

## 🎨 Results

### ✅ Correct Predictions

<p align="center">
  <img src="images/o3.png" width="280" style="margin: 5px">
  <img src="images/o4.png" width="280" style="margin: 5px">
  <img src="images/o5.png" width="280" style="margin: 5px">
</p>

The model successfully generates accurate captions for common scenarios including outdoor activities, animals, and sports. BLEU scores demonstrate strong visual understanding with **BLEU-1: 0.68-0.75** and **BLEU-2: 0.52-0.61**.

---

### ❌ Challenging Cases

<p align="center">
  <img src="images/o6.png" width="280" style="margin: 5px">
  <img src="images/o7.png" width="280" style="margin: 5px">
  <img src="images/o8.png" width="280" style="margin: 5px">
</p>

The model struggles with:

- Dynamic actions (climbing, skateboarding tricks)
- Multiple object recognition
- Complex environmental contexts (water, unusual perspectives)

---

## 🏁 Conclusion

This project successfully implements an **image caption generator** using **CNN-LSTM architecture** trained on the **Flickr8k dataset**.

### ✅ Key Achievements:

- Coherent and grammatically correct caption generation
- BLEU-1: **0.54-0.68** | BLEU-2: **0.35-0.52**
- Effective transfer learning with InceptionV3
- Implementation of Greedy and Beam Search strategies

### ⚠️ Limitations:

- Struggles with dynamic actions and complex scenes
- Difficulty with multiple object recognition
- Sometimes generates generic descriptions

### 🔮 Future Work:

- Implement attention mechanisms
- Train on larger datasets (MS-COCO, Flickr30k)
- Explore Transformer-based architectures
- Add more evaluation metrics (METEOR, CIDEr)

This project demonstrates the effectiveness of deep learning in bridging computer vision and natural language processing, with applications in assistive technologies, content moderation, and automated image analysis.

---

## 📚 References

1. **Kulkarni, G., et al. (2013)** – _Baby Talk: Understanding and generating simple image descriptions._ IEEE TPAMI.

2. **Ordonez, V., et al. (2011)** – _Im2Text: Describing images using 1 million captioned photographs._ NIPS.

3. **Vinyals, O., et al. (2015)** – _Show and Tell: A neural image caption generator._ CVPR.

4. **Hochreiter, S., & Schmidhuber, J. (1997)** – _Long Short-Term Memory._ Neural Computation.

5. **Xu, K., et al. (2015)** – _Show, Attend and Tell: Neural image caption generation with visual attention._ ICML.

6. **Szegedy, C., et al. (2016)** – _Rethinking the Inception Architecture for Computer Vision._ CVPR.

---

## 👥 Project Team

**Group:** GP5

**Team Members:**

- Duwarahavidyan J. (EG/2020/3919)
- Bandara W.M.T.H. (EG/2020/3849)
- Dissanayake T.D. (EG/2020/3917)
- Fernando S.A.D.S. (EG/2020/3929)

**Module:** EE8210 - Intelligent Systems Design  
**Institution:** University of Ruhuna, Faculty of Engineering  
**Date:** February 2026

---

<h4 align="center">🖼️ Bridging Vision and Language – Empowering Machines to See and Describe 🤖</h4>

<p align="center">
  <img src="https://img.shields.io/badge/Built%20With-Python%20%7C%20TensorFlow%20%7C%20Keras-blue?logo=python&logoColor=white">
  &nbsp;
  <img src="https://img.shields.io/badge/Powered%20By-InceptionV3%20%7C%20LSTM-orange?logo=tensorflow&logoColor=white">
  &nbsp;
  <img src="https://img.shields.io/badge/Task-Image%20Captioning-green?logo=googlephotos&logoColor=white">
</p>

---

## 📄 License

This project is licensed under the MIT License - feel free to use, modify, and distribute this code for educational and research purposes.

---

<p align="center">
  Made with ❤️ by GP5 Team | University of Ruhuna
</p>
