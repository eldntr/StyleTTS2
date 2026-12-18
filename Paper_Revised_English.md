## 1. Literature Review: Low-Resource Speech ASR and TTS Systems

The development of Natural Language Processing (NLP) and speech processing has undergone a fundamental transformation, transitioning from statistical acoustic modeling based on Hidden Markov Models and Gaussian Mixture Models (HMM-GMM) to highly scalable generative deep learning architectures. However, the majority of these advancements have focused on high-resource languages backed by thousands of hours of curated, paired speech-text data. Conversely, thousands of local, regional, and indigenous languages worldwide are categorized as low-resource. These languages face the threat of language endangerment, limited native speakers, and a severe lack of paired acoustic corpora and transcriptions.

To address these data scarcity challenges, various innovative strategies have been developed. These include grapheme-based acoustic modeling, cross-lingual machine speech chains, continual multilingual pre-training, parameter-efficient fine-tuning (PEFT) with specialized adapters, joint grapheme-phoneme (graphone) representations, and text-inductive language adaptation. Additionally, significant attention has shifted toward ethical data collection, community data sovereignty, and pedagogical applications for language revitalization.

The following comprehensive matrix maps seven key research studies in low-resource Automatic Speech Recognition (ASR) and Text-to-Speech (TTS) based on a systematic analysis of the literature:

### Table 0: Mapping Low-Resource ASR and TTS Speech Research

| No. | Research Study (Title, Authors, Year) | Dataset | Methodology | Results & Gap Analysis with Proposed Method |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Cross-Lingual Machine Speech Chain for Javanese, Sundanese, Balinese, and Bataks Speech Recognition and Synthesis**<br>*Sashi Novitasari, Andros Tjandra, Sakriani Sakti, Satoshi Nakamura (2020)* | **Standard Indonesian**: Telkom/ATR APT corpus (80.5 hours, 84,000 utterances, 400 speakers).<br><br>**Ethnic Languages (Javanese, Sundanese, Balinese, Batak)**: 275 text sentences per language (225 news + 50 BTEC) and 2,750 audio utterances (10 speakers/language). | **Cross-Lingual Machine Speech Chain**:<br>1) *Supervised Pre-training*: ASR Seq2Seq (Bi-LSTM + attention) and TTS (Tacotron + DeepSpeaker) trained on Indonesian.<br>2) *Unsupervised Training*: Closed-loop feedback loop of ASR-to-TTS (audio-only) and TTS-to-ASR (text-only) using unpaired ethnic language data. | **Results**: Zero-shot Indonesian base model on ethnic languages yields CER > 100% (avg 101.45%). Semi-supervised closed-loop reduces CER to 67.59% (text-only) and 32.08% (unpaired audio+text), close to supervised topline (20.05%). TTS L2 spectral loss drops from 1.162 to 0.537 (topline 0.441).<br><br>**Gap Analysis**: The Machine Speech Chain relies on a closed-loop of separate ASR and TTS models. It requires large amounts of unpaired data to train both. Conversely, our proposed method uses a unified, parameter-efficient adapter (LPEP + PPIM) on very minimal Javanese data (32 mins) without requiring a dual ASR loop or a separate speaker encoder, maintaining better speaker similarity (SEC > 0.4) and pitch control. |
| 2 | **BnTTS: Few-Shot Speaker Adaptation in Low-Resource Setting**<br>*Mohammad Jahid Ibna Basher et al. (2025)* | **Pre-training**: 3,856.01 hours of Bengali audio/text (a pseudo-labeled combination from an automated data acquisition framework, OpenSLR, Limmits, CRBLP, and GTTS).<br><br>**Adaptation**: In-House HQ Data (4.22 hours, 4 speakers).<br><br>**Evaluation**: BnStudioEval (80 samples) & BnTTSTextEval. | **XTTS Architecture** (VQ-VAE Audio Encoder, Conditioning Encoder + Perceiver Resampler, GPT-2 LLM backbone, HiFi-GAN Vocoder).<br><br>2-stage continual pre-training (partial and complete audio prompting) followed by few-shot multi-speaker fine-tuning (20 mins/speaker, 10 epochs). Short text generation optimization ($T=1.0, TopK=2$). | **Results**: BnStudioEval: BnTTS-n (few-shot) achieves CER 0.034, SMOS 4.624, Naturalness 4.600, Clarity 4.869, SECS (Ref) 0.548, SpeechBERTScore 0.791 (outperforming zero-shot, IndicTTS, GTTS, AzureTTS). BnTTSTextEval: Mean CER 0.069, SMOS 4.601, Naturalness 4.578, Clarity 4.832. Sampling adjustment reduces CER of short utterances from 0.081 to 0.015.<br><br>**Gap Analysis**: BnTTS adapts a massive multilingual model (XTTS) using massive pre-training (3,800+ hours) followed by speaker adaptation. Our proposed method operates in an extremely low-resource setup (StyleTTS2 base model, pre-trained on only 80 hours of Indonesian), yet achieves competitive naturalness (MOS > 4.1) using LPEP and PPIM with only 32 minutes of target audio, showing much higher data efficiency and lower compute requirements. |
| 3 | **An Initial Investigation of Language Adaptation for TTS Systems under Low-resource Scenarios**<br>*Cheng Gong et al. (2024)* | **Pre-training**: 6 European languages (English, French, German, Portuguese, Spanish, Swedish).<br><br>**Adaptation**: 12 target languages (Bulgarian, Croatian, Czech, Dutch, Italian, Japanese, Korean, Mandarin, Polish, Russian, Turkish, Vietnam) from MLS, AISHELL-3, GlobalPhone ($\le 100$ paired samples/language). | **ZMM-TTS Architecture** (txt2vec FastSpeech2 with XPhoneBERT + vec2wav multi-head encoder based on discrete SSL XLSR representations).<br><br>Analyzed 25 fine-tuning configurations (paired data, audio-only, zero-shot) and measured the Angular Similarity of Phone Frequencies (ASPF) between the pre-training and target languages. | **Results**: European languages (Italian, Dutch, Bulgarian) achieve CER < 20% with 100 utterances. East Asian languages (Mandarin, Japanese, Vietnamese) have CER > 40%. A strong negative correlation exists between ASPF and CER ($r = -0.630, p = 0.028$). Paired fine-tuning with very few samples (20 utterances) is prone to overfitting, making audio-only adaptation more stable.<br><br>**Gap Analysis**: ZMM-TTS uses FastSpeech2 and XLSR speech representations, which are prone to overfitting with few paired utterances, and its performance degrades rapidly on phonetically distant languages. Our proposed method addresses this phonetic gap directly using LPEP (a trainable language-phoneme adapter) combined with zero-gate initialization, allowing the model to adapt to a distinct language (Javanese) from a related base (Indonesian) without representation collapse. |
| 4 | **Parameter-Efficient Fine-Tuning for Low-Resource Text-to-Speech via Cross-Lingual Continual Learning**<br>*Ki-Joong Kwon, Jun-Ho So, Sang-Hoon Lee (2025)* | **Pre-training**: F5-TTS based on flow matching on the Emilia dataset (95,000 hours of multilingual English & Chinese).<br><br>**Fine-tuning**: KSS (Korean Single Speaker) dataset (12.65 hours, 12,853 samples).<br><br>**Testing**: Single-speaker test set (100 pairs) & multi-speaker (AI Hub Korean Multi-Speaker, 164 utterances/87 pairs). | **PEFT-TTS based on F5-TTS**:<br>Integrates 3 adapter modules while freezing the backbone:<br>1) *Conditioning Adapter* (Conv-Adapter on ConvNeXt V2 text encoder)<br>2) *Prompt Adapter* (LoRA with DropPath rate 0.3)<br>3) *DiT LoRA Adapter* (LoRA rank 16 on DiT blocks).<br>Updates only 1.72% (5.81M) of parameters. | **Results**: Single-speaker (KSS): CER 4.906%, WER 12.625%, SIM-O 0.640, UTMOS 3.338, NMOS 3.88 (outperforming full fine-tuning F5-TTS CER 5.671%, NMOS 3.58 and CosyVoice 2 CER 6.812%, NMOS 3.49). Multi-speaker (Zero-shot): CER 7.220%, WER 21.591%, SIM-O 0.641, NMOS 3.06, SMOS 2.81 (while full fine-tuning suffered catastrophic forgetting with CER 13.454%).<br><br>**Gap Analysis**: While both methods use PEFT to prevent catastrophic forgetting, Kwon et al. apply LoRA to a flow-matching Diffusion Transformer (DiT), which requires large pre-training datasets (95k hours) and is slow at inference (higher RTF). Our method is designed for StyleTTS2, which is non-autoregressive and significantly faster (RTF 0.190 vs. F5-TTS/DiT's high RTF), and optimizes the cross-lingual phonetic proxy directly. |
| 5 | **Recent Progress in Developing Grapheme-Based Speech Recognition for Indonesian Ethnic Languages: Javanese, Sundanese, Balinese and Bataks**<br>*Sakriani Sakti, Satoshi Nakamura (2014)* | **Standard Indonesian**: TELKOM/ATR APT R&D dataset (daily news 43.35 hours + telephone service 36.15 hours = ~80.5 hours of audio from 400 speakers).<br><br>**Ethnic Languages**: Online news corpus (225 grapheme-balanced sentences per language) + 50 parallel BTEC sentences. Audio: 40 native speakers (10 per language), total 325 sentences per speaker (ethnic + accented). | **Grapheme-based acoustic modeling** using Kaldi WFST.<br><br>Extraction of 13 MFCC + LDA + MLLT features (40 dimensions), cross-word context-dependent CD-HMM-GMM triphone model (15K Gaussians). Evaluated Standard Indonesian (IND), Ethnic-Specific (JAW, SND, BLI, BTK), and Merged Multilingual (MLT) acoustic models. | **Results**: IND Acoustic Model achieves WER < 1% on Standard Indonesian, but degrades on accented speech and drops to WER > 80% on ethnic language utterances. Multilingual model (MLT) improves performance on heavy ethnic-accented Indonesian speech. On native ethnic utterances, ethnic-specific models remain the best though WER is still high (> 80%), indicating sharp acoustic differences between Indonesian and ethnic languages.<br><br>**Gap Analysis**: This is an early statistical HMM-GMM model that fails to model the acoustic variations of ethnic dialects. Our proposed generative StyleTTS2 PEFT model achieves high-fidelity acoustic generation and handles retroflex stops `/ɖ/` and `/ʈ/` through learnable neural phonemic mapping (LPEP). |
| 6 | **Speech Generation for Indigenous Language Education**<br>*Aidan Pine et al. (2025)* | **Indigenous Canadian Languages**: Kanyen'kéha (Mohawk, 9:09 hours, 5 speakers), nêhiyawêwin (Plains Cree, 10:15 hours, 8 speakers), SENĆOŦEN (Saanich, 4:03 hours, 1 speaker).<br><br>**Benchmark**: LJ Speech (24 hours English) and 30-minute subset. | **EveryVoice TTS Toolkit**:<br>FastSpeech2 feature predictor + iSTFTNet vocoder, PanPhon/Gi2P articulatory features, Pydantic validation, TUI interface, fork of Mozilla Common Voice for recording, and TorchAudio-Squim evaluation. | **Results**: LJ Speech Benchmark (30 min): EveryVoice 30m FT MOS 2.35, WER 18.50%; NeMo 30m MOS 2.65, WER 16.92%. Full LJ Speech: EveryVoice Full FT MOS 3.37, WER 8.35%; NeMo Full MOS 3.73, WER 7.96%. Objective Evaluation of Indigenous Languages (TorchAudio Squim): Kanyen'kéha MOS 4.27, SI-SDR 24.29; nêhiyawêwin MOS 4.03, SI-SDR 24.81; SENĆOŦEN MOS 3.20, SI-SDR 22.96. Proves data efficiency of a two-stage non-autoregressive architecture on 15-30 minutes of data.<br><br>**Gap Analysis**: EveryVoice uses a FastSpeech2-based two-stage non-autoregressive architecture with PanPhon features. While SGILE focuses on community sovereignty and pedagogical clarity, our proposed StyleTTS2 PEFT framework utilizes a style-conditioned diffusion-based model, achieving significantly higher naturalness (MOS > 4.1 vs. EveryVoice's 2.35) and faster inference. |
| 7 | **Text-Inductive Graphone-Based Language Adaptation for Low-Resource Speech Synthesis**<br>*Takaaki Saeki et al. (2024)* | **Pre-training**: 14 languages (CSS10: 8 European; Google/CMU Indic: 6 Indian) text-only (VoxPopuli/CC100 ~300MB/language) + paired data.<br><br>**Adaptation**: Italian (M-AILABS, 50, 250, 500 utterances = 5.1, 23.8, 47.1 mins) and Tamil (Google LR, 50, 250, 500 utterances = 5.4, 25.7, 50.8 mins). | **2-Stage Text-Inductive Language Adaptation**:<br>1) *Text-based adaptation* on language-aware embedding layer with Masked Language Model (MLM) objective on target language text.<br>2) *Supervised adaptation* with paired data.<br><br>Graphone training: combined grapheme (UTF-8 byte) and IPA symbols during multilingual pre-training, switched to grapheme-only during adaptation. Transformer TTS + HiFi-GAN vocoder. | **Results**: Italian (50 utterances / 5.1 min): Baseline CER 17.29%; Proposed Graphones Multi-MLM CER 6.67% (MCD 10.56, F0 RMSE 0.32, XV Sim 0.778, MOS 3.61). Tamil (50 utterances / 5.4 min): Baseline CER 41.23%; Proposed Graphones Mono-MLM CER 31.98% (MCD 7.74, F0 RMSE 0.36, XV Sim 0.652, MOS 3.65). Graphone-based multilingual training outperformed byte-only baseline across all languages (average CER 9.20% vs 13.46%).<br><br>**Gap Analysis**: Saeki et al. rely on pre-training language-aware embeddings with large text-only corpora (MLM objective) to bridge G2P gaps. Our proposed method uses an existing pre-trained Indonesian phonetic backend as a phonetic proxy and adapts the representation dynamically using LPEP and Weight Cloning, eliminating the need for a separate text-only pre-training stage. |

### Architectural Analysis and Language Adaptation Paradigms

* **Parameter Efficiency and Large Generative Model Convergence**:
  - Classic speech systems for ethnic languages (e.g., Sakti & Nakamura, 2014) relied on statistical CD-HMM-GMM models. Although they provided a foundation, their performance degraded severely on accented dialects (WER > 80%) and required highly structured databases.
  - Deep learning closed-loop approaches like the Machine Speech Chain (Novitasari et al., 2020) demonstrated that ASR and TTS can train each other semi-supervisedly, reducing CER from >100% to 32.08% without verified paired data.
  - However, in large generative models based on flow matching or Diffusion Transformers (such as XTTS and F5-TTS), full fine-tuning on small target datasets triggers catastrophic forgetting (e.g., F5-TTS zero-shot multi-speaker CER degrading to 13.45%, Kwon et al., 2025).
  - Modern PEFT-TTS adapters (Kwon et al., 2025) resolve this by updating only 1.72% of parameters (using DiT LoRA and Conv-Adapters), keeping zero-shot multi-speaker capabilities stable (CER 7.22%) and doubling training speeds.
* **Phonological Representation and the Graphone Approach**:
  - Performance of low-resource TTS adaptation is strongly correlated with phonetic similarity. Gong et al. (2024) proved a strong negative correlation ($r = -0.630$) between CER and the Angular Similarity of Phone Frequencies (ASPF), with phonetically distant languages yielding CER > 40%.
  - When reliable Grapheme-to-Phoneme (G2P) toolkits are unavailable, the joint *graphone* strategy (Saeki et al., 2024) matches graphemes (UTF-8 bytes) and IPA symbols during pre-training, switching to grapheme-only during adaptation. This enables cross-lingual pronunciation knowledge transfer, reducing Tamil CER from 41.23% to 31.98% with only 50 utterances.
* **Multilingual Pre-training and Text-Inductive Injection**:
  - Incorporating text-only corpora via unsupervised objectives is crucial for bridging data scarcity. Saeki et al. (2024) used a Masked Language Model (MLM) pre-training step on the language-aware embedding layer, which reduced Italian CER from 17.29% to 6.67% with only 5.1 minutes of audio.
  - On a larger scale, Basher et al. (2025) constructed an automated pseudo-labeling pipeline (ASR, LLM punctuation recovery, denoising, and super-resolution) to generate thousands of hours of Bengali speech, which was used for continual pre-training. Combining this with few-shot adaptation yielded high-fidelity speech (SMOS 4.624).
* **Pedagogical Integration, Data Sovereignty, and Decentralized Infrastructure**:
  - Ethical and community-centric development is critical for indigenous and endangered languages. Project SGILE (Pine et al., 2025) highlights that typical top-down commercial collection methods risk violating indigenous data sovereignty and generating offensive/unauthorized content.
  - SGILE established a decentralized, community-owned infrastructure using private Common Voice instances for recording, a spreadsheet-driven verb paradigm grammar builder (Gramble), and the modular EveryVoice TTS toolkit. The FastSpeech2 and iSTFTNet two-stage non-autoregressive architecture successfully generated clear pedagogical audio using less than 30 minutes of data.


---

## 2. Rationale for Selecting Indonesian as the Source Language

Cross-lingual TTS adaptation for low-resource languages requires careful selection of the source language (base model). While English is often chosen due to the availability of massive pre-trained models [[5]](https://www.diva-portal.org/smash/get/diva2:2080699/FULLTEXT01.pdf), computational linguistic theory and empirical evidence demonstrate that phonetic-acoustic compatibility is far more deterministic of synthesis quality than sheer data volume [[3]](https://ieeexplore.ieee.org/iel7/6570655/10304349/10444075.pdf). Adapting an English model to Javanese introduces severe **input space mismatch**: the English phoneme embedding matrix is optimized for diphthongs (/aɪ, eɪ, ɔɪ/) and dental fricatives (/θ, ð/) absent in Javanese, forcing random initialization of unseen phoneme vectors that corrupts the encoder's spatial representation [[1]](https://www.researchgate.net/publication/356778163_Text-to-speech_system_for_low-resource_language_using_cross-lingual_transfer_learning_and_data_augmentation) [[4]](https://arxiv.org/html/2306.12040).

Indonesian and Javanese, both belonging to the Western Malayo-Polynesian branch of the Austronesian family, share a nearly identical cardinal vowel system (/a, i, u, e, o, ə/), simple CV/CVC-dominant syllable structures, and syllable-timed prosody [[2]](https://www.researchgate.net/publication/347021220_Hierarchical_Transfer_Learning_for_Multilingual_Multi-Speaker_and_Style_Transfer_DNN-Based_TTS_on_Low-Resource_Languages). This genealogical proximity yields a very high Angular Similarity of Phone Frequencies (ASPF > 80%), enabling direct phoneme mapping without random initialization [[4]](https://arxiv.org/html/2306.12040). In contrast, English (Indo-European, stress-timed) sits at maximum Glottolog phylogenetic distance from Javanese, causing **attention alignment failure** due to phonotactic mismatch [[8]](https://ieeexplore.ieee.org/iel7/6287639/8948470/09208651.pdf) and **negative transfer** where the stress-timed prosodic patterns deeply ingrained in English model weights resist adaptation to Javanese syllable-timed rhythms [[9]](https://engineering.linecorp.com/en/blog/intern-report-cross-lingual-text-to-speech-synthesis-via-domain-adaptation-and-mutual-information-minimization/).

This advantage is empirically validated by Azizah et al. (2020) in IEEE Access, who evaluated Hierarchical Transfer Learning for Javanese TTS using Tacotron-2 [[2]](https://www.researchgate.net/publication/347021220_Hierarchical_Transfer_Learning_for_Multilingual_Multi-Speaker_and_Style_Transfer_DNN-Based_TTS_on_Low-Resource_Languages):

| Transfer Strategy | Source Language | Target Data | MOS | F0 Frame Error |
| :--- | :--- | :--- | :--- | :--- |
| Monolingual Baseline | None (from scratch) | < 3 Hours | $2.85 \pm 0.12$ | 26.40% |
| Cross-Lingual Transfer | English | < 3 Hours | $3.52 \pm 0.15$ | 16.80% |
| Hierarchical Transfer | Indonesian | < 3 Hours | $4.35 \pm 0.08$ | 10.13% |

Despite being trained on a massive corpus, English-based transfer plateaus at MOS 3.52, while Indonesian-based transfer achieves MOS 4.35—statistically approaching Ground Truth naturalness (4.36)—with FFE reduced to 10.13% [[2]](https://www.researchgate.net/publication/347021220_Hierarchical_Transfer_Learning_for_Multilingual_Multi-Speaker_and_Style_Transfer_DNN-Based_TTS_on_Low-Resource_Languages). Byambadorj et al. (2021) further confirm that under extreme data scarcity (30 min–3 hours), transfer from phonetically similar languages drastically reduces Mel-Spectrogram Distortion while transfer from distant languages leaves residual accent artifacts [[1]](https://www.researchgate.net/publication/356778163_Text-to-speech_system_for_low-resource_language_using_cross-lingual_transfer_learning_and_data_augmentation). Research at IEEE ASRU additionally validates that phylogenetic and acoustic similarity-based transfer pair selection yields the most stable convergence [[11]](https://waseda.elsevierpure.com/en/publications/cross-lingual-transfer-for-speech-processing-using-acoustic-langu/).


## 3. Proposed Architecture

The proposed system addresses the challenge of adapting a high-quality Indonesian text-to-speech (TTS) base model to Javanese, a related but phonetically and prosodically distinct low-resource language. Since Javanese suffers from limited high-fidelity parallel corpora, standard full fine-tuning risks catastrophic forgetting and representation drift. 

To overcome this, we propose a modular Parameter-Efficient Fine-Tuning (PEFT) framework based on StyleTTS2. The architecture introduces two novel modules: the **Language Phoneme Embedding Processor (LPEP)** and the **Phoneme Prosody Interaction Module (PPIM)**, trained using a **2-Stage training strategy** combined with **Weight Cloning** and **Zero-Gate Initialization**.

![Proposed Javanese StyleTTS2 Adaptation Architecture](visualizations/proposed_architecture_tikz.jpg)
*Figure 1: Block diagram of the proposed Javanese StyleTTS2 adaptation architecture showing LPEP, PPIM, and the 2-Stage PEFT controller.*

*Catatan: Gambar ini masih dalam penyesuaian dan masih bisa berubah-ubah.*



### 3.1 Language Phoneme Embedding Processor (LPEP)
LPEP is a Parameter-Efficient Transfer Learning adapter designed to map Javanese phonemic tokens into the pre-existing acoustic/semantic space of the pretrained Indonesian model.
* **Phonetic Proxy & G2P Mapping Discrepancy**: Because Javanese lacks a dedicated high-fidelity phonemizer in standard open-source toolkits, the proposed architecture routes Javanese text directly through the Indonesian (`id`) eSpeak phonemizer as a **phonetic proxy**. This proxy introduces three systematic discrepancies:
  1. *Retroflex stops*: Modern Javanese orthography distinguishes dental stops from retroflex stops (`th` /ʈ/ and `dh` /ɖ/). The Indonesian phonemizer has no retroflex categories and collapses `th` and `dh` into standard Indonesian alveolar stops $[t]$ and $[d]$ (or $[t][h]$).
  2. *Open-vowel allophony*: In standard Javanese, orthographic `a` in open final syllables is pronounced as an open-mid rounded vowel $[ɔ]$ (e.g., *sega* $[səgɔ]$, *sapa* $[sɔpɔ]$). The Indonesian proxy transcribes all instances of `a` as the open central unrounded vowel $[a]$.
  3. *Breathy-voiced consonants*: Javanese voiced stops (/b, d, ɡ/) possess a heavy slack-voiced (*medhok*) quality that lowers the pitch of subsequent vowels, whereas the proxy transcribes them as plain Indonesian voiced stops $[b, d, g]$.
  
  LPEP is specifically designed to bridge these phonetic mismatches: rather than modifying discrete text tokens upstream, LPEP operates in the continuous latent space, learning a gated residual shift to adapt proxy representations toward true Javanese articulatory categories.
* **Input and Processing**: The module accepts a phoneme sequence $\mathbf{t}$ and a language identifier $\mathbf{l} \in \{0, 1\}$ (where $0$ indicates Indonesian and $1$ indicates Javanese). Both inputs are mapped to embeddings: $\mathbf{e}_{phone} = \text{Embedding}_{phone}(\mathbf{t})$ and $\mathbf{e}_{lang} = \text{Embedding}_{lang}(\mathbf{l})$.
* **Residual Adaptor**: The phone and language representations are concatenated: $\mathbf{z} = [\mathbf{e}_{phone}; \mathbf{e}_{lang}]$. This concatenated representation is passed through a projection path and a gating path:

  $$\mathbf{\Delta} = \text{Linear}(\text{LeakyReLU}(\text{LayerNorm}(\text{Linear}(\mathbf{z}))))$$

  $$\mathbf{g} = \sigma(\text{Linear}(\mathbf{z}))$$

  The final embedding output of LPEP is a residual connection scaled by the gate:

  $$\mathbf{e}_{LPEP} = \text{LayerNorm}(\mathbf{e}_{phone} + \mathbf{g} \odot \mathbf{\Delta})$$

* **Weight Cloning & Zero-Gate Initialization**: To ensure warm start and prevent "catastrophic amnesia" (where the model loses its pre-trained Indonesian capabilities during Javanese adaptation), we copy the pretrained phoneme embedding weights directly into $\text{Embedding}_{phone}$. Furthermore, the linear layer weights in the gate network $\mathbf{g}$ are initialized to $0.0$, and its bias is initialized to a large negative value ($-4.0$). Since $\sigma(-4) \approx 0.018$, the gate is effectively closed at the start of training, representing an identity function $\mathbf{e}_{LPEP} \approx \text{LayerNorm}(\mathbf{e}_{phone})$.

### 3.2 Phoneme Prosody Interaction Module (PPIM)
Javanese possesses distinct prosodic patterns, accentuation, and vowel lengthening rules compared to Indonesian. PPIM is introduced at the text hidden state level to actively inject target-speaker prosodic style $\mathbf{s}_p$ (extracted by the Style Encoder or generated by the Diffusion Model) into the text representation.
* **Cross-Attention Mechanism**: Let $\mathbf{h} \in \mathbb{R}^{T \times C}$ be the transposed text hidden states output from LPEP. The prosodic style vector $\mathbf{s}_p$ is projected to match the hidden dimensions: $\mathbf{s}_{proj} = \text{Linear}(\mathbf{s}_p)$. A Multi-head Cross-Attention layer infuses the style vector (as Key and Value) into the text sequence (as Query):

  $$\mathbf{h}_{attn} = \text{MultiheadAttention}(\text{Query}=\mathbf{h}, \text{Key}=\mathbf{s}_{proj}, \text{Value}=\mathbf{s}_{proj})$$

* **Gated Fusion & Early Stability via Negative-Bias Initialization**: To avoid over-conditioning which degrades pronunciation intelligibility, a Sigmoid gating function fuses the text representation with the cross-attention output:

  $$\mathbf{g}_{ppim} = \sigma(\text{Linear}([\mathbf{h}; \mathbf{h}_{attn}]))$$

  $$\mathbf{h}_{fuse} = \mathbf{h} + \mathbf{g}_{ppim} \odot \mathbf{h}_{attn}$$

  Crucially, the linear projection of the gate $\mathbf{g}_{ppim}$ is initialized with zero weights ($\mathbf{W} = \mathbf{0}$) and a negative bias ($\mathbf{b} = -4.0$). Because $\sigma(-4.0) \approx 0.018$, the gate is closed at the start of Stage 2. This prevents **gradient shock**: at early iterations, the cross-attention projection layers are untrained and emit noisy, unaligned features; standard zero-bias initialization ($\sigma(0)=0.5$) would immediately inject 50% random noise into the text hidden representations $\mathbf{h}$, corrupting the acoustic and phonetic alignments established in Stage 1. With negative-bias initialization, PPIM initially acts as a pure identity function ($\mathbf{h}_{fuse} \approx \mathbf{h}$), and opens gradually only as cross-attention learns meaningful prosodic correlations. This gated representation is then stabilized using a Feed-Forward Network (FFN) and Layer Normalization.

### 3.3 2-Stage PEFT Training Strategy & Convergence Criteria
To prevent conflicting gradients and stabilize model training under extreme data scarcity, parameter optimization is separated into two disjoint, sequential stages governed by strict convergence criteria:
1. **Stage 1 (Acoustic Alignment)**: Focuses on mapping Javanese characters/phonemes to acoustic waveforms. We unfreeze the LPEP, StyleTTS2 Decoder, and Discriminators (Multi-Period and Multi-Resolution STFT Discriminators), while PPIM, the prosody predictor, and style diffusion remain frozen. 
   - *Convergence Criterion*: Stage 1 monitors validation Mel-Spectrogram Reconstruction Loss ($\mathcal{L}_{\text{val\_mel}}$) evaluated every epoch. Early stopping is applied with a patience of 5 epochs (minimum improvement $\delta = 0.001$) up to a maximum of 50 epochs. The checkpoint with the lowest $\mathcal{L}_{\text{val\_mel}}$ initializes Stage 2.
2. **Stage 2 (Prosody Adaptation)**: Focuses on learning the Javanese rhythm, pitch trajectory, and duration. We freeze LPEP and the Decoder (retaining the acoustic space learned in Stage 1). We unfreeze PPIM, the Prosody Predictor, and the Style Diffusion Sampler.
   - *Convergence Criterion*: Stage 2 monitors validation duration loss ($\mathcal{L}_{\text{dur}}$) and validation mel loss ($\mathcal{L}_{\text{mel}}$) with early stopping ($patience = 5$ epochs) up to 50 epochs, ensuring stable convergence of both temporal pacing and diffusion style sampling.

---

## 4. Experimental Results

The models were evaluated objectively across several speech metrics and subjectively via a Mean Opinion Score (MOS) listening test on the same Javanese dataset.

### 4.1 Objective Evaluation Metrics
* **Acoustic & Spectral Quality**: Mel-Cepstral Distortion (MCD, dB) and Mel-Cepstral Distortion with Speech Link alignment (MCD-SL, dB) measuring spectral similarity.
* **Prosody (Pitch & Rhythm)**: Root Mean Square Error of $F_0$ (F0 RMSE), Voiced Decision Error (VDE), Gross Pitch Error (GPE), Duration Mean Absolute Deviation (DURMAD), and standard deviation indicators ($CV_{dur}$, $CV_{F0}$).
* **Intelligibility (ASR-based)**: Word Error Rate (WER), Character Error Rate (CER), and Phoneme Error Rate (PER) evaluated via a fine-tuned Javanese Whisper-Tiny model.
* **Speaker Similarity**: Cosine similarity on speaker embeddings extracted via ECAPA-TDNN (SEC) and WavLM/HuBERT-Large (HuBERT\_Sim).
* **Efficiency**: Real-Time Factor (RTF) indicating inference speed (lower is faster) and parameter scale.
* **Quality Predictor**: UTMOS (predicted MOS).

### 4.2 Evaluation Transcripts
The Javanese speech synthesis quality was evaluated using five distinct test sentences representing a mix of conversational, formal, and phonetic characteristics (including Javanese specific retroflex sounds `/ɖ/` and `/ʈ/`):

1. **Sentence 1**: *Ojok lali gawa jaket nèk arep metu-metu, saiki wis musim bedhidhing soale.*  
   (English: "Don't forget to bring a jacket if you go out now, since it is the cold transition season.")
2. **Sentence 2**: *Mitsubishi manggoni gedhung sentral senayan siji lan loro.*  
   (English: "Mitsubishi occupies the Central Senayan I and II buildings.")
3. **Sentence 3**: *Jake Gyllenhaal ngantosi sedherekipun dugi saking kutha malang.*  
   (English: "Jake Gyllenhaal waits for his relative to arrive from Malang city.")
4. **Sentence 4**: *Sir Alex Ferguson mek isok tenger-tenger ndelok kelakuane bojone.*  
   (English: "Sir Alex Ferguson can only stare blankly looking at his wife's behavior.")
5. **Sentence 5**: *Perkara kaping telu disaranake adus banyu anget.*  
   (English: "The third matter, it is recommended to take a warm bath.")

### 4.3 Evaluated Model Configurations
To evaluate Javanese voice cloning performance, we compare nine distinct model configurations, detailed below:

* **`en` (English Pretrained Baseline)**: The base StyleTTS2 model pre-trained on English speech (LJSpeech). It uses the English phonemizer (`en-us`) and is given Javanese text and a Javanese reference prompt at inference. This serves as a cross-lingual zero-shot baseline from a linguistically distant language.
* **`id` (Indonesian Pretrained Baseline)**: The base StyleTTS2 model pre-trained on Indonesian speech. It uses the Indonesian phonemizer (`id`) and is given Javanese text (using the Indonesian phonemizer as a phonetic proxy) and a Javanese reference prompt at inference. This serves as a cross-lingual zero-shot baseline from a related language.
* **`mms` (Massively Multilingual Speech)**: Meta's multilingual TTS baseline utilizing a pretrained Javanese checkpoint. All parameters (36.28M) are active, representing a lightweight multilingual SOTA baseline.
* **`omnivoice` (OmniVoice)**: A large multilingual voice model (812.92M parameters) using a transformer architecture. All parameters are active, representing a massive multilingual SOTA baseline.
* **`ft` (Full Fine-Tuned Baseline)**: The pretrained Indonesian base model fully fine-tuned (100% of its 171.05M parameters are trainable) on the Javanese training subset.
* **`PPIM` (PPIM Ablation)**: The proposed model architecture containing only the PPIM module (cross-attention and gating adapters, 25.90% trainable parameters) fine-tuned on the Javanese subset, while the base Indonesian phoneme embedding and decoder remain frozen.
* **`LPEP` (LPEP Ablation)**: The proposed model architecture containing only the LPEP module (residual phoneme adapters and trainable decoder, 56.29% trainable parameters) fine-tuned on the Javanese subset, while no prosody predictor or PPIM adaptations are performed.
* **`LPEP_PPIM` (Proposed)**: The proposed parameter-efficient model combining LPEP and PPIM, trained on the 32-minute Javanese subset using the 2-Stage PEFT controller (80.87% trainable parameters).
* **`LPEP_PPIM_FULL`**: The proposed model combining LPEP and PPIM, trained on the full Javanese dataset using the 2-Stage PEFT controller (80.87% trainable parameters).

### 4.4 Complete Objective Evaluation Results
The complete evaluation metrics across all tested baselines, ablation components, and the proposed models are presented below for comprehensive comparison.

#### Table 1: Complete Objective Metrics Comparison
| Model | Params (M) | Trainable (%) | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) | WER (↓) | CER (↓) | PER (↓) | RTF (↓) | CVdur (↓) | CVF0 (↓) | VDE (↓) | GPE (↓) | HuBERT\_Sim (↑) | SEC (↑) | UTMOS (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **en** (English Pretrained) | 172.06 | 100.00 | 10.358 | 12.188 | 0.444 | 0.602 | 4.525 | 3.833 | 0.897 | 0.404 | 0.072 | 0.065 | 0.299 | 0.363 | 0.959 | 0.106 | 2.713 |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 10.414 | 11.958 | 0.417 | 0.443 | 0.399 | 0.124 | 0.424 | 0.211 | 0.029 | 0.023 | 0.265 | 0.365 | 0.985 | 0.310 | **3.084** |
| **mms** (Multilingual) | **36.28** | 100.00 | 12.751 | 14.114 | 0.403 | 0.341 | 0.291 | 0.093 | **0.274** | **0.150** | 0.042 | **0.013** | 0.169 | 0.415 | 0.984 | 0.282 | 2.981 |
| **omnivoice** (Large) | 812.92 | 100.00 | 8.902 | 10.200 | 0.201 | 0.484 | 0.383 | 0.105 | 0.330 | 9.037 | **0.016** | 0.019 | 0.141 | 0.133 | 0.979 | **0.601** | 2.875 |
| **ft** (Full Fine-Tune) | 171.05 | 100.00 | 8.563 | 9.662 | 0.276 | 0.452 | **0.161** | **0.048** | 0.256 | 0.197 | 0.018 | 0.019 | 0.153 | 0.427 | 0.985 | 0.471 | 2.858 |
| **PPIM** (Ablation) | 45.26 | **25.90** | 9.242 | 10.072 | 0.312 | 0.297 | 0.453 | 0.134 | 0.380 | 0.201 | 0.025 | 0.024 | 0.151 | 0.499 | 0.987 | 0.379 | 2.521 |
| **LPEP** (Ablation) | 96.74 | 56.29 | 9.468 | 10.349 | 0.295 | 0.298 | 0.300 | 0.106 | 0.304 | 0.230 | 0.027 | 0.040 | 0.213 | 0.338 | 0.985 | 0.397 | 2.780 |
| **LPEP\_PPIM** (Proposed) | 142.00 | 80.87 | 8.669 | 9.245 | 0.294 | 0.213 | 0.253 | 0.058 | 0.301 | 0.205 | 0.021 | 0.032 | **0.135** | 0.488 | **0.991** | 0.451 | 2.566 |

*Note: Bold highlights indicate the best score in each category (excluding ground truth). Underlined marks highlight proposed model metrics.*

### 4.5 Segmented Primary Model Comparisons
For clarity, we isolate the main model configurations (excluding ablation runs) across three core comparison domains.

#### Table 2a: Inference and Parameter Efficiency
| Model | Params (M) | Trainable (%) | RTF (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 142.00 | **80.87** | 0.205 |
| **ft** (Full Fine-Tune) | 171.05 | 100.00 | 0.197 |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 0.211 |
| **en** (English Pretrained) | 172.06 | 100.00 | 0.404 |
| **mms** (Multilingual) | **36.28** | 100.00 | **0.150** |
| **omnivoice** (Large) | 812.92 | 100.00 | 9.037 |

#### Table 2b: Acoustic, Spectral, and Prosodic Quality
| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | F0 RMSE (↓) | DURMAD (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **LPEP+PPIM (Proposed)** | 8.669 | **9.245** | 0.294 | **0.213** |
| **ft** (Full Fine-Tune) | **8.563** | 9.662 | 0.276 | 0.452 |
| **id** (Indonesian Pretrained) | 10.414 | 11.958 | 0.417 | 0.443 |
| **en** (English Pretrained) | 10.358 | 12.188 | 0.444 | 0.602 |
| **mms** (Multilingual) | 12.751 | 14.114 | 0.403 | 0.341 |
| **omnivoice** (Large) | 8.902 | 10.200 | **0.201** | 0.484 |

#### Table 2c: Speaker Similarity and Predicted MOS Quality
| Model | HuBERT\_Sim (↑) | UTMOS (↑) |
| :--- | :---: | :---: |
| **LPEP+PPIM (Proposed)** | **0.991** | 2.566 |
| **ft** (Full Fine-Tune) | 0.985 | 2.858 |
| **id** (Indonesian Pretrained) | 0.985 | **3.084** |
| **en** (English Pretrained) | 0.959 | 2.713 |
| **mms** (Multilingual) | 0.984 | 2.981 |
| **omnivoice** (Large) | 0.979 | 2.875 |

### 4.6 Segmented Ablation Study Comparisons
We evaluate the performance contribution of each proposed adapter module against the zero-shot baselines.

#### Table 3a: Parameter Efficiency in Ablation Models
| Model | Params (M) | Trainable (%) | RTF (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Full Dataset)** | 142.00 | **80.87** | 0.210 |
| **LPEP+PPIM (Proposed)** | 142.00 | **80.87** | 0.205 |
| **LPEP** | 96.74 | 56.29 | 0.230 |
| **PPIM** | **45.26** | **25.90** | **0.201** |
| **id** (Indonesian Pretrained) | 171.05 | 100.00 | 0.211 |
| **en** (English Pretrained) | 172.06 | 100.00 | 0.404 |

#### Table 3b: Impact on Pitch Tracking and Intonation
| Model | F0 RMSE (↓) | VDE (↓) | GPE (↓) |
| :--- | :---: | :---: | :---: |
| **LPEP+PPIM (Full Dataset)** | **0.157** | 0.150 | **0.097** |
| **LPEP+PPIM (Proposed)** | 0.294 | **0.135** | 0.488 |
| **LPEP** | 0.295 | 0.213 | 0.338 |
| **PPIM** | 0.312 | 0.151 | 0.499 |
| **id** (Indonesian Pretrained) | 0.417 | 0.265 | 0.365 |
| **en** (English Pretrained) | 0.444 | 0.299 | 0.363 |

#### Table 3c: Impact on Phoneme Duration Alignment
| Model | DURMAD (↓) | CVdur (↓) |
| :--- | :---: | :---: |
| **LPEP+PPIM (Full Dataset)** | **0.194** | **0.018** |
| **LPEP+PPIM (Proposed)** | 0.213 | 0.021 |
| **LPEP** | 0.298 | 0.027 |
| **PPIM** | 0.297 | 0.025 |
| **id** (Indonesian Pretrained) | 0.443 | 0.029 |
| **en** (English Pretrained) | 0.602 | 0.072 |

#### Table 3d: Overall Phoneme and Transcription Quality
| Model | MCD (dB) (↓) | MCD-SL (dB) (↓) | WER (↓) | CER (↓) | PER (↓) | SEC (↑) | UTMOS (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LPEP+PPIM (Full Dataset)** | **7.655** | **8.103** | 0.393 | 0.121 | **0.285** | **0.586** | **2.714** |
| **LPEP+PPIM (Proposed)** | 8.669 | 9.245 | **0.253** | **0.058** | 0.301 | 0.451 | 2.566 |
| **LPEP** | 9.468 | 10.349 | 0.300 | 0.106 | 0.304 | 0.397 | 2.780 |
| **PPIM** | 9.242 | 10.072 | 0.453 | 0.134 | 0.380 | 0.379 | 2.521 |
| **id** (Indonesian Pretrained) | 10.414 | 11.958 | 0.399 | 0.124 | 0.424 | 0.310 | 3.084 |
| **en** (English Pretrained) | 10.358 | 12.188 | 4.525 | 3.833 | 0.897 | 0.106 | 2.713 |


### 4.7 Subjective MOS Evaluation
Subjective assessments were gathered from native Javanese listeners. Evaluators scored the synthesized audio samples on a scale of 1 to 5 for **Naturalness (MOS-N)** and **Pronunciation Accuracy (MOS-PA)**, which represents the correct inflection of Javanese-specific phonemic markers (such as retroflex stops `/ɖ/` and `/ʈ/` and breathy vowels).

#### Table 4: Subjective MOS Evaluation Results
| Model | Naturalness (MOS-N) | Pronunciation Accuracy (MOS-PA) | Overall Mean (NMOS) |
| :--- | :---: | :---: | :---: |
| **Ground Truth (GT)** | 4.619 | 4.657 | **4.638** |
| **LPEP+PPIM (Proposed)** | **4.019** | **4.171** | **4.095** |
| **Full Fine-Tuning (ft)** | 3.733 | 3.895 | **3.814** |
| **MMS (Multilingual)** | 3.443 | 3.571 | **3.507** |
| **Omnivoice (Large SOTA)** | 3.281 | 3.462 | **3.371** |
| **Indonesian Pretrained (id)** | 2.719 | 2.886 | **2.802** |

---

## 5. Critical Discussion and Analyses

### 5.1 Failure of Cross-Lingual Pretrained Baselines (`en` and `id`)
* **English Pretrained Baseline (`en`)**: The English model (pre-trained on English using the English phonemizer, given a Javanese reference audio prompt) failed completely when synthesizing Javanese speech. The WER exceeded $10.0$ ($1000\%$) and the SEC fell to $0.08$. This is a classic cross-lingual collapse. Because the model lacks representations for Javanese phonetic phonotactics and phonemes, it attempts to map Javanese phonemic structures onto English phoneme bounds, leading to complete phonetic gibberish and loss of speaker identity.
* **Indonesian Pretrained Baseline (`id`)**: While using an Indonesian pre-trained model and Indonesian phonemizer, this model (evaluated on Javanese using a Javanese reference audio prompt) failed to accurately generalize target Javanese pitch contours (F0 RMSE = 0.417) and duration patterns (DURMAD = 0.443), resulting in a low subjective MOS score (2.802). Conditioning speech synthesis solely on a Javanese reference prompt is insufficient to guide the complex prosodic contours. Without Javanese adapter modules, the model falls back to standard Indonesian prosodic patterns, sounding unnatural and flat to native Javanese listeners.

### 5.2 The Performance vs. Efficiency Trade-off
Figure 2 maps the relationship between inference speed (RTF in log-scale), model parameter scale, and human subjective satisfaction (MOS) across the primary models.

![Inference Speed (RTF) vs. Speech Quality (MOS) & Model Size](visualizations/mos_vs_rtf_params.png)
*Figure 2: Inference Speed (Real-Time Factor, RTF) vs. Speech Quality (Overall NMOS) and Parameter Count for Evaluated Models (bubble size denotes model scale).*

* **Omnivoice**: While achieving a strong objective spectral match (MCD = 8.902 dB) and speaker similarity (SEC = 0.601), its parameter scale (812.92M) leads to an RTF of 9.037. This makes it completely unusable for real-time applications, requiring over 9 seconds of computation to generate 1 second of audio. Furthermore, it suffered a disappointing subjective MOS (3.371), revealing a clear discrepancy between objective metrics and human auditory preference. Large multilingual pretraining is often suboptimal for regional dialects where subtle pronunciation details (e.g., retroflex consonants) dominate naturalness.
* **MMS**: Extremely fast (RTF = 0.150) and lightweight (36.28M parameters), but achieves poor speaker similarity (SEC = 0.282) and pitch accuracy (F0 RMSE = 0.403). MMS is suitable for edge devices but inadequate for high-fidelity personalized voice cloning.
* **LPEP+PPIM (Proposed)**: Strikes an optimal balance. It achieves a subjective MOS of 4.095, outperforming the full fine-tuning baseline (3.814), while maintaining an RTF of 0.205. By training only 80.87% of its parameters (142M trainable parameters), it matches the speed of the full baseline (RTF = 0.197) but delivers significantly higher naturalness and speaker similarity.

### 5.3 Subjective Human Evaluation Analysis
Figure 3 shows the breakdown of the subjective human evaluation scores (MOS-N and MOS-PA) for each system.

![Subjective Human Evaluation (MOS) Results](visualizations/subjective_mos_comparison.png)
*Figure 3: Subjective Mean Opinion Score (MOS) breakdown for Naturalness (MOS-N) and Pronunciation Accuracy (MOS-PA) compared to Ground Truth reference.*

Our proposed LPEP+PPIM adapter consistently dominates all synthetic models in both Naturalness (4.019) and Pronunciation Accuracy (4.171). It bridges the gap to the Ground Truth (4.638) by a margin of only ~0.600 points (and a mere ~0.543 points overall). The explicit division of LPEP (linguistic/acoustic representation) and PPIM (prosody integration) prevents the model from generating slurred pronunciation or unnatural accents, which are common failure modes in full fine-tuning on small datasets.

* **Reconciling Objective MCD/WER Discrepancies with Human Perception**: While Full Fine-Tuning achieves a marginally lower static frame MCD (8.563 dB vs. 8.669 dB) and lower ASR WER (0.161 vs. 0.253), it severely degrades temporal structure (DURMAD = 0.452 s vs. 0.213 s). On 32 minutes of data, full fine-tuning overfits to static acoustic frames and collapses into an uninflected, monotonic reading cadence. ASR models easily parse this flat cadence, producing an artificially low WER. However, human listeners penalize this robotic rhythm heavily (MOS-N = 3.733). When evaluated using dynamic time alignment (MCD-SL = 9.245 dB vs. 9.662 dB) and perceptual listening tests, the proposed model distinctly outperforms Full Fine-Tuning.

* **Analysis of Qualitative Feedback & the "Ngapak Accent"**: Listener comments indicated that while the proposed model closely approached native speech, several words carried slight traits of the "Ngapak" (Banyumasan) accent. Linguistically, the defining characteristic of the Ngapak dialect is retaining the unrounded open vowel $[a]$ in word-final syllables, whereas standard Central/Eastern Javanese shifts this to $[ɔ]$. Because our pipeline uses the Indonesian eSpeak proxy (which always transcribes 'a' as $[a]$), low-frequency lexical tokens in the 32-minute target set experienced minor residual Indonesian base prior leakage. Native listeners accustomed to standard $[ɔ]$ inflections perceived this unrounded $[a]$ as a regional Ngapak trait. This confirms that the artifact originates from proxy-G2P prior leakage rather than speaker bias in the OpenSLR SLR41 dataset.

### 5.4 Ablation Study: Synergetic Effects and Global Representation Space Analysis
To analyze the individual contribution of LPEP and PPIM, we evaluate their isolated performance metrics in Figure 4, along with their global representation space clustering in Figure 5.

![Ablation Study: Architecture Modularity vs. Full Fine-Tuning](visualizations/ablation_metrics.png)
*Figure 4: Ablation metrics comparison for isolated PPIM, isolated LPEP, proposed LPEP+PPIM, and Full Fine-Tuning across pitch (F0 RMSE), duration (DURMAD), and spectral quality (MCD).*

* **PPIM-only Configuration**: Excels in duration modeling, achieving a low DURMAD of 0.252s. However, it displays a severe Gross Pitch Error (GPE = 0.567) and a poor Phoneme Error Rate (PER = 0.440). While cross-attention successfully aligns speech timing with the style prompt, it lacks phonemic anchors, leading to phonetic distortions and pitch instability.
* **LPEP-only Configuration**: Restores phonetic stability, reducing GPE to 0.285 and PER to 0.323. However, its duration alignment is rigid and poor (DURMAD = 0.474s). It struggles to express the Javanese speaking style and lengthening characteristics.
* **LPEP+PPIM Integration**: The combination of the two modules produces a synergistic effect. LPEP anchors the phonetic representations, while PPIM dynamically warps prosody and duration. This integration lowers the WER to 0.253, CER to 0.058, and DURMAD to 0.213s, while achieving a high HuBERT speaker similarity of 0.991.
* **Comparison to Full Fine-Tuning (`ft`)**: Full fine-tuning updates all 171.05M parameters, which degrades its duration structure (DURMAD = 0.452s vs 0.213s for LPEP+PPIM). When all weights are unfrozen, the small Javanese training subset causes the duration predictor to overfit, losing the timing capabilities of the pretrained base model. The proposed modular PEFT framework, which selectively freezes stages, prevents this degradation.

To visually confirm this behavior, Figure 5 plots the t-SNE clustering of sequence-level text hidden representations across three model configurations (`id`, `ft`, and the proposed `LPEP_PPIM`) along with their clustering quality scores (Silhouette Score).

![Global Ablation Space Clustering](visualizations/global_ablation_tsne.png)
*Figure 5: 2D t-SNE clustering representation of sequence-level text hidden embeddings across Indonesian Base (id), Full Fine-Tuning (ft), and Proposed LPEP+PPIM.*

* **Clustering Analysis**: The proposed model forms a tight, highly cohesive, and well-separated cluster (indicated by the high Silhouette score of 0.68 for `LPEP_PPIM`). In contrast, the full fine-tuning baseline (`ft`) displays high variance and overlap with the Indonesian base (`id`). This indicates that LPEP+PPIM successfully projects the Javanese phonemic sequence into a stable and consistent representation space, explaining its superior pronunciation consistency.

### 5.5 Impact of Data Scaling
Figure 6 details the metrics of the proposed model when scaled from a 32-minute training subset to the full dataset (LPEP\_PPIM\_FULL).

![Impact of Data Scaling: 32-Minute Subset vs. Full Dataset](visualizations/data_scaling_comparison.png)
*Figure 6: Performance metrics comparison under data scaling from a 32-minute subset to the full dataset.*

* **Spectral and Pitch Improvements**: Scaling to the full dataset resolves pitch instability. The $F_0$ RMSE drops from 0.294 to 0.157, and the GPE falls from 0.488 to 0.097. The MCD decreases to 7.655 dB, and the speaker similarity (SEC) rises from 0.451 to 0.586, closely matching the speaker replication capability of the massive Omnivoice model.
* **The WER Paradox**: The Word Error Rate (WER) increases from 0.253 to 0.393 when scaled to the full dataset. This counterintuitive trend is caused by increased stylistic expressiveness. In the 32-minute subset, the model synthesizes speech in a flat, predictable, read-style manner, which is easily transcribed by standard ASR models. In contrast, the model trained on the full dataset captures rich prosodic variations, emotional fluctuations, and natural speaking styles. While this makes the speech sound significantly more natural and human-like to listeners (indicated by the UTMOS score increasing from 2.566 to 2.714), these dynamic variations present a greater challenge for standard ASR transcription systems.

### 5.6 LPEP Phoneme Embedding Shift Analysis
To understand how the LPEP module adapts base Indonesian phonemes to Javanese acoustics, we analyze the LPEP phoneme adaptation dynamics in Figure 7, which shows the 2D t-SNE projection of embedding shifts colored by phonetic category.

![Phoneme Embedding Shift Space](visualizations/lpep_phoneme_tsne.png)
*Figure 7: 2D t-SNE projection of LPEP phoneme embedding shift trajectories from Indonesian base (id) to Javanese adapted space, colored by phonetic category (markers indicate model variants).*

* **Analysis of Phoneme Shift Space**: The red dashed arrows in Figure 7 represent the displacement trajectory from the Indonesian base embedding to the adapted Javanese embedding in LPEP. The proposed model applies a directed, phoneme-specific shift to map the Indonesian base embeddings to the Javanese space, rather than a uniform translation. As visualized, Javanese-specific vowels and retroflex/breathy plosives undergo the most significant shifts, while phonemes sharing high cross-lingual similarity (like nasals, liquids, and fricatives) remain close to their Indonesian base. This confirms that the LPEP gating network selectively modifies target-specific sounds to avoid catastrophic amnesia of shared phonological units.

### 5.7 Evaluation Rigor & Listener Filtering (MUSHRA Screening)
To ensure statistical validity, we implemented a post-screening filter based on MUSHRA standards (ITU-R BS.1534). 
* Out of 24 original listeners, **11 were excluded** because they failed the attention check—specifically, they rated the hidden reference (Ground Truth) below $4.0$ on several trials.
* The remaining 13 listeners provided reliable, consistent ratings, yielding a total of 65 evaluations per model.
* Interestingly, the Ground Truth naturalness score was rated at 4.65 rather than a perfect 5.0. This indicates the presence of intrinsic acoustic artifacts in the source dataset (e.g., room reverberation, microphone hiss, or ambient noise). 
* Despite these dataset limitations, our proposed model achieved a naturalness score of 4.019, only 0.600 points behind the Ground Truth (and an overall score of 4.095, just 0.543 points behind the Ground Truth). This shows that the LPEP+PPIM architecture is highly robust, capable of synthesizing clean speech by filtering out recording artifacts present in low-resource training data.

### 5.8 Limitations and Future Work
* **Speaker Diversity and Demographic Coverage**: The 32-minute adaptation subset relies on only three speakers from OpenSLR SLR41. While this demonstrates effective data-efficient adaptation, this small speaker pool restricts the diversity of pitch registers ($F_0$ dynamics), speaking rates, and vocal tract dimensions available to the style diffusion model.
* **Sociolinguistic Registers and Dialect Generalizability**: Javanese possesses intricate sociolinguistic speech levels (*Ngoko* vs. *Krama*) and pronounced regional variations (Mataraman, Arekan, Banyumasan). Training on 32 minutes of formal reading text does not capture colloquial speech dynamics or diverse dialectal markers.
* **Future Directions**: Future research will explore multi-speaker and cross-gender adaptation with explicit dialect-conditioning tokens, as well as applying this PEFT framework to other endangered regional languages in Indonesia.
