# Source and licensing review
This release candidate is derived from the user-supplied recovered source
(`uxlstmbot.py`, `WBCassifier_moona_base.py`, `age_model_external_dataset_BRAPIDD.py`,
`pretrained_our_proposed_model.py`, and `prediction_moona.py`).

The architecture depends on UxLSTM's `nnunetv2.nets.vision_lstm` implementation
and dynamic-network-architectures. UxLSTM upstream:
https://github.com/tianrun-chen/xLSTM-UNet-Pytorch

Confirm the upstream commit, dependency licences, original attribution notices,
the appropriate repository licence and the FOMO data/weight redistribution
terms before making any public release. No licence is invented here.
The previous repository setup referenced commit
6176c06468ea8cca36b01890c872990fa538adc6; compatibility with this older checkpoint
is not yet established. Prefer the original working environment and record
actual versions and source hash using tools/check_environment.py.
