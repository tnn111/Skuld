# Skuld's data files

pLM-109Mf_calibration.tsv: the calibration fitted for the language model pLM-109Mf, which turns its scores into
evidence on the scale of Skuld's gene model (models.py ties it to the model's weights by SHA-256). The weights
themselves (about 438 MB) are an asset of the GitHub release, downloaded once and checked. The gene model's own files are
built into skuld-core (skuld-core/models).
