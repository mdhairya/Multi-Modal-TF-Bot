import argparse
import configparser
from pathlib import Path


def load_arrays(path, config):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        if not {"images", "questions", "answers"} <= set(archive.files):
            raise ValueError("Dataset must contain images, questions and answers")
        images, questions, answers = (archive[key] for key in ("images", "questions", "answers"))
    size = config.getint("MODEL_VIT", "image_size")
    length = config.getint("TRAINING", "max_seq_length")
    if images.ndim != 4 or images.shape[1:] != (size, size, 3) or len(images) == 0:
        raise ValueError(f"images must have shape (N, {size}, {size}, 3) with N > 0")
    if images.dtype != np.uint8:
        raise ValueError("images must be uint8 RGB pixels")
    if questions.shape != (len(images), length) or answers.shape != (len(images),):
        raise ValueError("questions and answers must align with images and the configured sequence length")
    for name, values, bound in (
        ("questions", questions, config.getint("TRAINING", "vocab_size")),
        ("answers", answers, config.getint("TRAINING", "num_answers")),
    ):
        if values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= bound:
            raise ValueError(f"{name} must contain integer IDs in [0, {bound})")
    return images.astype("float32") / 255, questions.astype("int32"), answers.astype("int32")

def train_step(model, images, questions, answers, optimizer, loss_fn, train_acc_metric):
    import tensorflow as tf

    with tf.GradientTape() as tape:
        predictions = model((images, questions), training=True)
        loss = loss_fn(answers, predictions)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    train_acc_metric.update_state(answers, predictions)
    return loss

def main(argv=None):
    parser = argparse.ArgumentParser(description="Train VQA from an aligned NPZ dataset.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.ini"))
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)
    config = configparser.ConfigParser()
    try:
        with args.config.open(encoding="utf-8") as handle:
            config.read_file(handle)
        arrays = load_arrays(args.dataset, config)
        epochs = args.epochs if args.epochs is not None else config.getint("TRAINING", "epochs")
        batch_size = config.getint("TRAINING", "batch_size")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
    except (OSError, ValueError, configparser.Error) as exc:
        parser.error(str(exc))

    import tensorflow as tf
    from vqa_model import VQAModel
    
    # Initialize Model, Optimizer, and Metrics
    model = VQAModel(config)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=config.getfloat('TRAINING', 'learning_rate'))
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()

    dataset = tf.data.Dataset.from_tensor_slices(arrays)
    dataset = dataset.shuffle(min(len(arrays[0]), 1024), seed=17).batch(batch_size)
    for epoch in range(epochs):
        epoch_loss = tf.keras.metrics.Mean()
        for images, questions, answers in dataset:
            loss = train_step(model, images, questions, answers, optimizer, loss_fn, train_acc_metric)
            epoch_loss.update_state(loss, sample_weight=tf.shape(answers)[0])
        print(f"Epoch {epoch + 1}/{epochs}: loss={float(epoch_loss.result()):.4f}, "
              f"accuracy={float(train_acc_metric.result()):.4f}")
        train_acc_metric.reset_state()

if __name__ == "__main__":
    main()
