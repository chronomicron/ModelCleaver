# Future model-fit tools

This directory is reserved for standalone operations that plan or apply a model-fit change. No Group 1–4 fit command is implemented here yet.

The first proposed command is `mc-placement`. Its first milestone is an offline `--plan-only` operation using a saved artifact reference, hardware snapshot, and pinned runtime capability fixture. It should write a reviewable JSON plan without loading a model, changing an artifact, or applying runtime settings. See the [Model Fit roadmap](../../../../docs/optimization/roadmaps/MODEL_FIT_ROADMAP.md) and [Mentat recommendations](../../../../docs/reviews/Mentat_Model_Fit_Recommendations.md).
