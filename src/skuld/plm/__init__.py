"""The protein language model pLM-109Mf: its alphabet (vocab.py), its network (model.py) and the scoring of candidate
proteins (score.py). Taken from the language-model project's scorer (score_sequences_fast.py, mlm_model.py and
mlm_data.py; the scores behind Skuld's calibration were made with the same windows, arithmetic and batching), keeping only
what Skuld uses."""
