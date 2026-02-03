# Единый список классов для Data Prep, Training, Inference, Validation
# 1 background + 12 типов форм по README
CLASSES = [
    "background",
    "1040f", "f1040sa", "f1040sb", "f1040sc", "f1040sd", "f1040se",
    "f1040s1", "f1040s2", "f1040s3",
    "f8863", "f8812", "f2441",
]
LABEL2ID = {name: i for i, name in enumerate(CLASSES)}
ID2LABEL = {i: name for i, name in enumerate(CLASSES)}
NUM_LABELS = len(CLASSES)
