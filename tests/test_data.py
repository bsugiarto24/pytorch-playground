from chicken_detector.data import CLASS_NAMES, image_transforms


def test_class_order_is_binary_contract():
    assert CLASS_NAMES == ("not_chicken", "chicken")


def test_eval_transform_accepts_pil_image(tmp_path):
    from PIL import Image

    image = Image.new("RGB", (32, 32), color="white")
    tensor = image_transforms(image_size=64, train=False)(image)

    assert tuple(tensor.shape) == (3, 64, 64)

