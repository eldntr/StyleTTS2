# Response to Reviewers' Comments

**Paper ID:** #1571347847  
**Paper Title:** Phoneme-Prosody Interaction Modeling in StyleTTS2 for Cross-Lingual Adaptation  
**Authors:** Eldintaro Farrandi Arisdani, Imam Mustafa Kamal, Adifa Widyadhani Chanda D'Layla, Wawan Firgiawan, Dini Adni Navastara, Bintang Nuralamsyah  
**Conference:** 2026 8th International Conference on Computer Engineering, Network, and Intelligent Multimedia (CENIM 2026)  

---

## Dear Reviewers and Technical Program Committee,

We sincerely thank the Technical Program Committee and the reviewers for the encouraging feedback, insightful remarks, and constructive suggestions regarding our manuscript. We are pleased that the reviewers recognized the core strengths of our work, including:
1. The vital importance of extremely low-resource cross-lingual speech adaptation;
2. The novel architectural synergy of LPEP and PPIM;
3. The rigorous evaluation methodology combining objective benchmarking with native-speaker subjective testing; and
4. The interpretability provided by our t-SNE latent space projections.

We have addressed all improvement suggestions thoroughly. Below, we provide our detailed point-by-point response outlining the technical clarifications and the corresponding revisions made in the manuscript.

---

## Point-by-Point Responses to Reviewer 1

### Comment 1: Specific G2P Configuration and Phoneme Set Mapping
> **Reviewer Comment:**  
> *"Clarify the specific G2P configuration used; while the paper mentions using the Indonesian eSpeak phonemizer, it should explicitly list the phoneme set mapping for Javanese-specific sounds like retroflex stops."*

#### Author Response:
Thank you for this valuable suggestion. In our setup, target Javanese orthography was passed directly to the standard Indonesian (`id`) eSpeak phonemizer (`phonemizer.backend.EspeakBackend(language='id')`) without a customized Javanese G2P front-end or phonetic dictionary. This experimental choice was intentional to model a truly low-resource scenario where neither a dedicated target G2P nor native phonetic experts are available.

Under the Indonesian eSpeak backend, Javanese-specific phonological distinctions undergo the following proxy mappings:
1. **Retroflex Stops:** Javanese phonemic retroflex stops, represented orthographically by `th` (/ʈ/) and `dh` (/ɖ/), are collapsed into standard Indonesian dental/alveolar stops:
   - `th` $\rightarrow$ alveolar stop $[t]$ (or the cluster $[t][h]$)
   - `dh` $\rightarrow$ alveolar stop $[d]$ (or $[d][h]$)
   Neither retroflex stop /ʈ/ nor /ɖ/ exists in the Indonesian eSpeak output.
2. **Open-Vowel Allophony:** In standard Central/Eastern Javanese, orthographic `a` in open final syllables is pronounced as an open-mid back rounded vowel $[ɔ]$ (e.g., *sega* $[səgɔ]$, *sapa* $[sɔpɔ]$). The Indonesian eSpeak proxy treats all instances of `a` as the open central unrounded vowel $[a]$.
3. **Breathy-Voiced (Murmured) Consonants:** Javanese voiced stops (/b, d, ɡ/) possess a heavy/slack-voiced quality (*medhok*) that lowers the pitch and introduces breathiness into subsequent vowels. The Indonesian proxy transcribes them as plain voiced stops $[b, d, g]$.

**Role of LPEP:**  
These G2P limitations provide the exact motivation for the **Language Phoneme Embedding Processor (LPEP)**. LPEP does not replace the symbol stream upstream; instead, it receives the proxy phoneme tokens along with the language identifier $l \in \{0, 1\}$ and computes a gated residual offset ($\mathbf{\Delta} \odot \mathbf{G}_p$). This dynamically shifts the latent representation of proxy tokens (e.g., adapting proxy $[d]$ and $[t]$ embeddings toward target Javanese retroflex acoustic coordinates) in the text encoder latent space.

#### Manuscript Modifications:
We have expanded **Section III (Proposed Method)** and **Section IV-A (Dataset and Preprocessing)** with an explicit mapping summary:
> *"Because no dedicated Javanese G2P engine is available in standard open-source toolkits, Javanese graphemes are processed directly by the Indonesian eSpeak phonemizer (`id`). This proxy mapping collapses Javanese retroflex stops (`th` /ʈ/ and `dh` /ɖ/) into standard Indonesian alveolar stops ($[t]$ and $[d]$), and maps open final `a` ($[ɔ]$ in standard Javanese) to $[a]$. The proposed LPEP module is designed precisely to mitigate this proxy discrepancy: it receives the proxy phonetic tokens along with a language identifier and learns a gated residual shift $\mathbf{\Delta} \odot \mathbf{G}_p$ in the continuous embedding space, adapting proxy representations toward true Javanese articulatory categories without requiring a dedicated target-language G2P engine."*

---

### Comment 2: Discrepancy in Table IV (Full Fine-Tuning vs. Proposed Model)
> **Reviewer Comment:**  
> *"Address the discrepancy in Table IV where Full Fine-Tuning achieves a lower (better) MCD and WER than the proposed model, yet the proposed model is claimed to "outperform" it based on subjective scores and duration metrics."*

#### Author Response:
We appreciate this astute observation. We have clarified the nuanced trade-offs between static acoustic metrics and dynamic temporal/perceptual performance:

1. **Acoustic Frame vs. Temporal Alignment Trade-off:**
   - Full Fine-Tuning (FT) achieves a slightly lower Mel-Cepstral Distortion (**MCD = 8.563 dB** vs. **8.669 dB** for the Proposed Model, a marginal difference of only $0.106\text{ dB}$) and a lower Word Error Rate (**WER = 0.161** vs. **0.253**).
   - However, when evaluated with dynamic temporal alignment, the Proposed Model attains a superior Speech-Link MCD (**MCD-SL = 9.245 dB** vs. **9.662 dB** for FT).
   - Crucially, Full Fine-Tuning suffers severe degradation in duration and rhythm modeling: FT yields a Duration Mean Absolute Deviation (**DURMAD = 0.452 s**), which is **more than double** that of our proposed model (**DURMAD = 0.213 s**).
2. **The "Flat Reading" Phenomenon in ASR vs. Native Human Perception:**
   - On an extremely small dataset (32 minutes), unfreezing all 171.05M parameters in Full Fine-Tuning leads to local frame-level overfitting. The model settles into an uninflected, monotonic "text-reading" delivery. Because this speech lacks natural pitch contours and rhythmic pauses, the Whisper ASR model transcribes it with fewer word-boundary errors, explaining the lower WER.
   - However, native Javanese listeners judge speech based on authentic prosodic cadence, syllable timing, and natural expressive inflection. In blind subjective evaluations by native speakers:
     - **Naturalness MOS (MOS-N):** Proposed **4.019** vs. FT **3.733** (+$0.286$ gain).
     - **Pronunciation Accuracy MOS (MOS-PA):** Proposed **4.171** vs. FT **3.895** (+$0.276$ gain).
   - Listener feedback confirms that while FT's individual words were intelligible, its cadence was perceived as "stiff and robotic, like reading a text", whereas the Proposed model was praised for "natural inflection, authentic intonation, and native-like rhythm."

Therefore, the proposed model outperforms Full Fine-Tuning not by winning every isolated frame-level metric, but by preserving temporal duration fidelity and delivering substantially superior perceptual naturalness and pronunciation accuracy, all while updating ~80.87% of parameters and avoiding catastrophic forgetting.

#### Manuscript Modifications:
In **Section IV-C (Objective Evaluation)** and **Section IV-D (Subjective Evaluation)**, we have revised the text to accurately reflect this trade-off:
> *"While Full Fine-Tuning achieves slightly lower static frame MCD (8.563 dB vs. 8.669 dB) and lower ASR WER (0.161 vs. 0.253), it severely compromises temporal prosody, resulting in a DURMAD of 0.452 s—more than double that of the proposed model (0.213 s). The lower WER of Full Fine-Tuning is characteristic of an over-regularized, monotonic reading cadence that is easily parsed by ASR models but lacks authentic prosodic variation. Under dynamic time warping, the proposed model achieves a superior MCD-SL (9.245 dB vs. 9.662 dB) and significantly higher native-listener ratings (MOS-N of 4.019 vs. 3.733; MOS-PA of 4.171 vs. 3.895), proving that joint LPEP and PPIM adaptation preserves temporal-rhythmic integrity where full fine-tuning overfits."*

---

### Comment 3: Detailed Explanation of Two-Stage Convergence Criteria
> **Reviewer Comment:**  
> *"Provide a more detailed explanation of the "two-stage training strategy," specifically the convergence criteria used to trigger the transition from Stage 1 to Stage 2."*

#### Author Response:
Thank you for requesting this clarification. In the revised manuscript, we provide a complete description of the training phases, active modules, loss functions, and convergence thresholds:

- **Stage 1 (Phonetic Alignment & Acoustic Decoder Adaptation):**
  - *Active parameters:* LPEP module, text aligner, acoustic decoder, and adversarial discriminators (Multi-Period and Multi-Resolution STFT discriminators).
  - *Frozen parameters:* PPIM module, prosody predictor (duration, F0, energy), and style diffusion network.
  - *Monitored loss:* Validation Mel-Spectrogram Reconstruction Loss ($\mathcal{L}_{\text{val\_mel}}$) computed on the hold-out validation set at the end of each epoch.
  - *Convergence & Transition Criterion:* Training runs with early stopping ($patience = 5$ epochs with minimum improvement threshold $\delta = 0.001$) up to a maximum limit of 50 epochs. When validation loss plateaus for 5 consecutive epochs, Stage 1 terminates, and the checkpoint achieving the lowest $\mathcal{L}_{\text{val\_mel}}$ is loaded as the frozen acoustic backbone for Stage 2.
- **Stage 2 (Prosodic Interaction & Style Diffusion Adaptation):**
  - *Frozen parameters:* LPEP and acoustic decoder (locking the acoustic-phonetic alignment established in Stage 1).
  - *Active parameters:* PPIM cross-attention and gating layers, prosody predictor, and style diffusion network.
  - *Monitored losses:* Joint validation loss comprising Duration Loss ($\mathcal{L}_{\text{dur}}$) and Mel Reconstruction Loss ($\mathcal{L}_{\text{mel}}$).
  - *Convergence Criterion:* Early stopping with $patience = 5$ epochs monitoring duration and spectral loss convergence, up to 50 epochs.

This sequential transition decouples acoustic frame alignment from style-prosody diffusion, preventing conflicting gradient updates from destabilizing the model under scarce target data.

#### Manuscript Modifications:
In **Section III-C (Two-Stage PEFT Training Strategy)**, we added:
> *"The transition between training stages is strictly governed by validation loss convergence. In Stage 1, LPEP, the decoder, and adversarial discriminators are trained while PPIM and style diffusion remain frozen. Validation mel-spectrogram reconstruction loss ($\mathcal{L}_{\text{val\_mel}}$) is evaluated after each epoch. Stage 1 terminates when $\mathcal{L}_{\text{val\_mel}}$ fails to improve for 5 consecutive epochs ($patience = 5$, $\delta = 0.001$) or reaches 50 epochs. The best checkpoint initializes Stage 2, during which LPEP and the decoder are frozen to lock acoustic alignment, while PPIM, the prosody predictor, and style diffusion are optimized until validation duration and mel losses converge under the same early stopping criteria."*

---

### Comment 4: Origin of the "Ngapak Accent" in Listener Feedback
> **Reviewer Comment:**  
> *"Expand the discussion on the "Ngapak accent" mentioned in the qualitative feedback to explain if this is a result of the specific speakers in the 32-minute dataset or a bias in the Indonesian base model."*

#### Author Response:
We thank the reviewer for highlighting this intriguing linguistic aspect. The perception of a slight "Ngapak" (Banyumasan dialect) accent reported by several evaluators stems primarily from **Indonesian base model and proxy G2P bias**, compounded by the small data volume, rather than the native dialects of the speakers in OpenSLR SLR41:

1. **Phonological Background:**
   - In standard Central/Eastern Javanese (Solo, Yogyakarta, Surabaya, and Malang—dialects spoken by over 78% of our evaluation panel), orthographic `a` in word-final open syllables is realized as an open-mid rounded vowel $[ɔ]$ (e.g., *basa* $[bɔsɔ]$, *teka* $[təkɔ]$).
   - In contrast, the Banyumasan ("Ngapak") dialect is phonologically characterized by retaining the open central vowel $[a]$ in word-final positions (e.g., *basa* $[basa]$, *teka* $[təka]$), which identical to standard Indonesian pronunciation.
2. **Mechanism of Accent Leakage:**
   - Because our pipeline feeds Javanese text into the Indonesian eSpeak backend, orthographic `a` is systematically mapped to $[a]$.
   - In our 32-minute target dataset (3 speakers), frequent lexical items received sufficient gradient updates in LPEP to adapt $[a] \rightarrow [ɔ]$. However, low-frequency words in the test sentences experienced partial under-adaptation (*residual Indonesian bias*), where the base Indonesian model's unrounded $[a]$ pronunciation prevailed.
   - To native listeners accustomed to the standard $[ɔ]$ cadence, hearing word-final $[a]$ was immediately perceived as characteristic of the Ngapak dialect.

We have clarified this linguistic dynamic in the manuscript, noting that it reflects proxy G2P leakage on sparse lexical tokens rather than dialectal bias in the source dataset.

#### Manuscript Modifications:
In **Section IV-D (Subjective Evaluation)**, we have added:
> *"The qualitative feedback noted occasional traits resembling the 'Ngapak' (Banyumasan) dialect on certain words. Linguistically, the hallmark of the Ngapak dialect is the pronunciation of word-final open 'a' as $[a]$, whereas standard Central and Eastern Javanese realizes it as $[ɔ]$. Because the Indonesian proxy G2P maps all 'a' graphemes to $[a]$, words with low representation in the 32-minute training subset experienced minor residual prior leakage from the Indonesian base model. To native listeners accustomed to standard $[ɔ]$ inflections, these unrounded vowels sounded characteristic of the Ngapak accent, confirming that the trait arises from proxy-phonemizer bias rather than speaker artifacts in the SLR41 dataset."*

---

### Comment 5: Author Email Typo and Affiliation Consistency
> **Reviewer Comment:**  
> *"Correct the typographical error in the author's email address (dini navastara@if.its.ac.id contains a space) and ensure all affiliations are formatted consistently."*

#### Author Response:
We apologize for this inadvertent formatting error. We have corrected the author block:
- Corrected email address: `dini_navastara@if.its.ac.id` (space removed, underscore restored).
- All six authors now share identical institutional affiliations, formatted uniformly according to IEEE conference standards:
  > *Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia*

#### Manuscript Modifications:
The author header on Page 1 has been updated:
```latex
\author{
  \IEEEauthorblockN{Eldintaro Farrandi Arisdani}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  5025221299@student.its.ac.id}
  \and
  \IEEEauthorblockN{Imam Mustafa Kamal}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  imamkamal@its.ac.id}
  \and
  \IEEEauthorblockN{Adifa Widyadhani Chanda D'Layla}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  7025251012@student.its.ac.id}
  \and
  \IEEEauthorblockN{Wawan Firgiawan}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  7025252004@student.its.ac.id}
  \and
  \IEEEauthorblockN{Dini Adni Navastara}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  dini_navastara@if.its.ac.id}
  \and
  \IEEEauthorblockN{Bintang Nuralamsyah}
  \IEEEauthorblockA{\textit{Department of Informatics} \\
  \textit{Institut Teknologi Sepuluh Nopember}\\
  Surabaya, Indonesia \\
  bintang@if.its.ac.id}
}
```

---

### Comment 6: Limitations of the 32-Minute Dataset (Speaker Diversity & Prosody Generalizability)
> **Reviewer Comment:**  
> *"Include a brief discussion on the limitations of using only 32 minutes of data regarding speaker diversity and its impact on the generalizability of the prosody model."*

#### Author Response:
We agree completely that addressing dataset limitations strengthens the scholarly rigor of the paper. We have added a dedicated discussion on this point in Section V.

Specifically, we discuss three limitations:
1. **Demographic & Pitch Range Diversity:** The 32-minute subset consists of only 3 speakers from OpenSLR SLR41. While sufficient for proof-of-concept parameter-efficient adaptation, this sample size cannot capture the full acoustic variation across speaker age groups, fundamental frequency ($F_0$) registers, and vocal tract dimensions.
2. **Dialectal and Sociolinguistic Registers:** Javanese exhibits rich sociolinguistic stratification (*Ngoko, Krama Madya, Krama Inggil*) and multiple regional dialects (Mataraman, Arekan, Banyumasan). Adapting on 32 minutes of neutral reading-style speech limits the prosodic generalizability of PPIM and the diffusion sampler when encountering highly expressive, conversational, or dialect-specific utterances.
3. **Implications for Future Research:** This limitation highlights the need for future investigations into multi-speaker, cross-gender adaptation with explicit dialectal embedding conditioning.

#### Manuscript Modifications:
In **Section V (Conclusion and Future Work)**, we inserted:
> *"Limitations and Future Work: Although the proposed framework achieves high naturalness on only 32 minutes of speech, this target subset comprises only three speakers. Such limited speaker diversity naturally restricts the variety of fundamental frequency registers, speaking tempos, and vocal tract characteristics captured by PPIM and Style Diffusion. Furthermore, Javanese features complex sociolinguistic speech levels (e.g., Ngoko vs. Krama) and regional dialects that cannot be fully encapsulated in 32 minutes of reading speech. Future work will investigate expanding this framework to multi-speaker, cross-gender adaptation and incorporating explicit dialect-conditioned embeddings to improve prosodic generalizability across diverse speech registers."*

---

### Comment 7: Full Documentation of Missing Citations ([12], [15]) in References
> **Reviewer Comment:**  
> *"Ensure all citations mentioned in the text (e.g., [12], [15]) are fully documented in a References section, as they were missing from the provided manuscript text."*

#### Author Response:
We thank the reviewer for bringing this to our attention. In our camera-ready revision, we audited all 15 references cited throughout Sections I through V and verified that every in-text citation corresponds to a fully formatted, complete bibliographic entry in the References section.

Specifically:
- **Reference [12]:** N. Houlsby *et al.*, "Parameter-efficient transfer learning for NLP," in *Proc. ICML*, PMLR vol. 97, 2019, pp. 2790–2799.
- **Reference [15]:** K. Sodimana *et al.*, "A Step-by-Step Process for Building TTS Voices Using Open Source Data and Framework for Bangla, Javanese, Khmer, Nepali, Sinhala, and Sundanese," in *Proc. The 6th Intl. Workshop on Spoken Language Technologies for Under-Resourced Languages (SLTU)*, Gurugram, India, 2018, pp. 66–70.

We also corrected a minor typesetting alignment glitch in Table VI (Ablation Study) on Page 6, where parameter counts and MCD column values were misaligned.

#### Manuscript Modifications:
All entries in the **References** section have been verified and formatted according to the IEEE Transactions/Conference bibliography style.

---

### Comment 8: Negative-Bias Initialization of the PPIM Gate & Early Training Stability
> **Reviewer Comment:**  
> *"Elaborate on the "negative-bias initialization" for the PPIM gate to explain how this specifically prevents early training instability."*

#### Author Response:
We appreciate the opportunity to elaborate on this critical architectural mechanism. In PPIM, the gated fusion layer regulates the injection of prosodic cross-attention features into the text representations:
$$\mathbf{Y}_{\text{PPIM}} = \text{LayerNorm}(\mathbf{H} + \mathbf{G}_r \odot \mathbf{A})$$
where $\mathbf{G}_r = \sigma(\mathbf{W}_g [\mathbf{H}; \mathbf{A}] + \mathbf{b}_g)$.

In our implementation, the linear gate parameters are initialized with $\mathbf{W}_g = \mathbf{0}$ and $\mathbf{b}_g = -4.0$:
$$\mathbf{G}_r^{(0)} = \sigma(-4.0) = \frac{1}{1 + e^{4.0}} \approx 0.017986 \approx 0.018$$

**How this prevents early training instability:**
1. **Preventing Gradient Shock from Untrained Attention:** At the onset of Stage 2, the cross-attention projection weights ($\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$) are initialized randomly and output uncalibrated, noisy representations $\mathbf{A}$. If a standard zero-bias initialization were used ($\mathbf{b}_g = 0 \implies \sigma(0) = 0.5$), this 50% random noise injection would immediately corrupt the text representations $\mathbf{H}$, inducing massive "gradient shock" across the network and destabilizing the phoneme-acoustic alignments learned in Stage 1.
2. **Preserving Pretrained Identity (Warm-Start):** Initializing $\mathbf{b}_g = -4.0$ suppresses the residual contribution of the attention module to under 2% ($\mathbf{G}_r \approx 0.018$), effectively causing PPIM to function as an identity pass-through:
   $$\mathbf{Y}_{\text{PPIM}} \approx \text{LayerNorm}(\mathbf{H})$$
   This guarantees that Stage 2 starts from the exact converged state of Stage 1 without performance regression.
3. **Smooth and Autonomous Adaptation:** As training progresses and the multi-head attention weights learn meaningful correlations between linguistic tokens and target prosodic style vectors $\mathbf{s}_p$, backpropagated gradients smoothly open $\mathbf{G}_r$ only where prosodic inflection is beneficial, ensuring stable and monotonic loss reduction.

#### Manuscript Modifications:
In **Section III-B (Phoneme Prosody Interaction Module)**, we expanded the explanation following Equation (2):
> *"To prevent early training instability, the linear projection in $\mathbf{G}_r$ is initialized with weights $\mathbf{W}_g = \mathbf{0}$ and bias $\mathbf{b}_g = -4.0$, yielding an initial gate value of $\sigma(-4.0) \approx 0.018$. At the start of Stage 2, cross-attention projection matrices ($\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$) output untrained, noisy features. Standard zero-bias initialization ($\sigma(0) = 0.5$) would immediately inject substantial noise into the text representations $\mathbf{H}$, inducing gradient shock and corrupting the phonetic alignments learned in Stage 1. By forcing $\mathbf{G}_r \approx 0$ initially, $\mathbf{Y}_{\text{PPIM}} \approx \text{LayerNorm}(\mathbf{H})$, ensuring PPIM acts as a pure identity pass-through. As cross-attention weights gradually learn valid correlations between text tokens and target prosodic style $\mathbf{S}$, the gate opens progressively and selectively without disrupting linguistic stability."*

---

## IEEE Compliance & Final Submission Checklist

We confirm that all administrative requirements outlined in the acceptance notification have been satisfied:
1. **IEEE Format Compliance:** The camera-ready paper adheres to the IEEE two-column conference format.
2. **Similarity Rating:** The similarity index is maintained at 5%, well below IEEE's 20% tolerance limit.
3. **AI Disclosure:** As generative AI tools were used exclusively for grammatical polishing and stylistic editing, disclosure has been noted in accordance with IEEE AI Policy.
4. **IEEE PDF eXpress Validation:** The revised PDF will be verified via IEEE PDF eXpress using Conference ID `72329X`.
5. **Electronic Copyright Transfer:** The IEEE eCF (electronic Copyright Form) will be completed prior to the camera-ready deadline.
6. **Author Registration:** Registration is being completed in compliance with the author guidelines at `https://its.id/CENIM2026-GUIDE`.

We thank the reviewers once again for their valuable time and constructive guidance in improving our manuscript.
