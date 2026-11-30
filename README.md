Audio Deepfake Detection: Forensic vs. Black-Box Comparison

Does a forensic, feature-based detector generalize better to unseen deepfake voices than a standard black-box deep-learning detector?

This repository contains the experimental code and results for my thesis. It compares two approaches on the same unseen data: two speakers, each with a genuine recording and a voice clone made with KikiVoice.

Motivation

Most audio deepfake detectors are trained to recognize the "signatures" of specific fake-generation methods, and several papers report that they fail on unseen conditions (Müller et al., 2022; Chen et al., 2020; Xie et al., 2025). Forensic voice comparison, by contrast, relies on physical properties of the vocal tract and is used in real casework. This project tests whether that interpretable approach holds up better when the detector meets voices and cloning tools it has never seen.

The two approaches
	Fighter A: black box	Fighter B: forensic
Style	Mainstream deep-learning approach	Interpretable, forensic approach (Yang et al., 2026)
Input	Raw audio, learned Wav2Vec2 representations	Vowel formants (F1/F2) at phoneme level
Model	Pretrained mo-thecreator/Deepfake-audio-detection (Wav2Vec2-based)	Per-vowel Gaussian Mixture Models, leave-one-out
Metrics	Accuracy	Accuracy, Cllr, EER
Fighter A pipeline

Audio file -> Hugging Face transformers audio-classification pipeline -> "real" / "fake" label with a confidence score. The model is used as-is, with no retraining. It reports 98.8% accuracy on its own benchmark.

Fighter B pipeline
Whisper transcribes the audio.
Montreal Forced Aligner produces phoneme-level timestamps.
Parselmouth / Praat extracts F1/F2/F3 at the midpoint of each vowel.
A Gaussian Mixture Model is fit per vowel type for real and fake tokens (features standardized, reg_covar=1e-2).
Leave-one-out cross-validation: each token is held out and scored with a likelihood ratio.
Metrics: accuracy, Cllr (calibration of the scores), EER (equal error rate).
Results
	Fighter A (black box)	Fighter B (forensic)
Speaker 1	1/2 correct. Called everything "fake" at 99.99% confidence	58.52% accuracy (270 tokens, 13 vowels), Cllr 3.012, EER 42.21%
Speaker 2	1/2 correct. Called everything "real" at 99.99% confidence	61.04% accuracy (326 tokens, 16 vowels), Cllr 2.424, EER 38.63%
Overall	2/4 = 50% (chance level), bias flips direction between speakers, always ~99.99% confident	Consistently ~59-61%, modest but stable and above chance

Main finding: the forensic approach generalized more consistently to unseen speakers than the pretrained black-box detector, even though the black-box model reports 98.8% accuracy on its own benchmark. Fighter A was extremely confident (99.99%) when wrong, so its confidence gave no warning of failure. Fighter B was imprecise and poorly calibrated, but stayed above chance with no extreme high-confidence errors, and each decision can be traced to measured formant values.

Limitations
Fighter A is an existing pretrained model, not trained for this comparison. Its failure may partly reflect a mismatch between its training distribution and these recording conditions and KikiVoice artifacts. It does not prove that all black-box detectors fail to generalize.
The sample is small: 2 speakers and 4 Fighter A predictions in total. A larger speaker pool would make the claim stronger.
Fighter B's Cllr and EER are weak because of small per-vowel sample sizes (4-12 tokens per class in some vowels).
Repository structure
audio-deepfake-detection/
├── README.md
├── .gitignore
├── environment_thesis.yml
├── environment_fighterA.yml
├── fighter_a_blackbox/
│   └── run_wav2vec2_detector.ipynb
├── fighter_b_forensic/
│   └── formant_gmm_pipeline.ipynb
├── data/
│   ├── combined_real_fake_formants.csv
│   └── combined_t2_formants.csv
└── results/
    └── comparison_table.md

Audio recordings are not included, because they are personal voice data. The CSVs contain only extracted formant measurements.

Reproducing the experiments

Two separate conda environments are needed. Installing transformers + torch in the same environment as TensorFlow, Whisper and scikit-learn caused a silent segmentation fault on Apple Silicon.

Fighter B (forensic)

bash
conda env create -f environment_thesis.yml
conda activate thesis
jupyter notebook fighter_b_forensic/formant_gmm_pipeline.ipynb

Montreal Forced Aligner and its English acoustic model and dictionary must be installed separately; see the MFA documentation.

Fighter A (black box)

bash
conda create -n fighterA python=3.10
conda activate fighterA
pip install transformers torch soundfile
conda install -c conda-forge ffmpeg
jupyter notebook fighter_a_blackbox/run_wav2vec2_detector.ipynb

To run on your own data, record a genuine sample, create a clone with KikiVoice (or another tool), and place both files where the notebooks expect them.

Tools

Python 3.10, Whisper, Montreal Forced Aligner, Parselmouth/Praat, scikit-learn, Hugging Face Transformers, PyTorch, KikiVoice.

References
Yang, T., Sun, C., Lyu, S., Rose, P. (2026). Forensic deepfake audio detection using segmental speech features. Forensic Science International, 379, 112768. (Fighter B methodology)
Müller, N.M., Czempin, P., Dieckmann, F., Froghyar, A., Böttinger, K. (2022). Does Audio Deepfake Detection Generalize? arXiv:2203.16263.
Chen, T., Kumar, A., Nagarsheth, P., Sivaraman, G., Khoury, E. (2020). Generalization of Audio Deepfake Detection. Odyssey 2020.
Xie, Y., Lu, Y., Fu, R., Wen, Z., Wang, Z., Tao, J., et al. (2025). The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio. IEEE/ACM TASLP, 33.
mo-thecreator/Deepfake-audio-detection, Hugging Face (Fighter A model).

The full 19-paper literature review is part of the written thesis.

