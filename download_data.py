import tensorflow_datasets as tfds

dataset, info = tfds.load(
    "cats_vs_dogs",
    data_dir="./data/tfds",
    with_info =True,
    as_supervised=True
)

print(info)
print(info.features["label"].names)