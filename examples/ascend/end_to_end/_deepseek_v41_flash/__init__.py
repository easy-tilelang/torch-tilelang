"""Single-device adaptation of DeepSeek-V4.1-Flash for synthetic multimodal inference.

Model, vision and Engram code adapted from the inference sources in
https://github.com/easy-tilelang/DeepSeek-V4.1-Flash-1017/tree/8d74f25/inference
(MIT, see LICENSE-DeepSeek). The small configuration, synthetic inputs, NPU
adaptations and tensor implementations of the six kernel interfaces are based on
https://github.com/easy-tilelang/deepseek-v41-mini-repro/blob/e8ac241/upstream/upstream_repro.py
(Apache-2.0, see LICENSE-mini-repro).
"""
