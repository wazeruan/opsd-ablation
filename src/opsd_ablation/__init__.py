"""2x2 ablation of on-policy self-distillation (OPSD).

Cells (the teacher is always the same model, prompted with the verified trace):

    A  off-policy + hard : SFT on self-rewritten traces
    B  off-policy + soft : teacher-forced KD on the same self-rewritten traces
    C  on-policy  + hard : cross-entropy to the teacher's top-1 token on student rollouts
    D  on-policy  + soft : OPSD (full-vocabulary divergence on student rollouts)
    E  reference         : SFT on the original expert traces
"""

CELLS = {
    "A": {"policy": "off", "signal": "hard", "traces": "rewrite"},
    "B": {"policy": "off", "signal": "soft", "traces": "rewrite"},
    "C": {"policy": "on", "signal": "hard", "traces": None},
    "D": {"policy": "on", "signal": "soft", "traces": None},
    "E": {"policy": "off", "signal": "hard", "traces": "expert"},
}
