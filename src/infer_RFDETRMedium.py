import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium
import os
from pathlib import Path

model = RFDETRMedium(pretrain_weights=r"output/checkpoint.pth", resolution=640, num_classes=1)
model.optimize_for_inference()


images = [os.path.join(r"inference", i) for i in os.listdir(r"inference") if i.endswith(".jpg") ]

for i in images:
    image = Image.open(i)
    image_name = Path(i).stem

    detections = model.predict(image, threshold=0.5)

    labels = [
        f"dog {confidence:.2f}"
        for confidence in detections.confidence
    ]

    mask_annotation = sv.MaskAnnotator()
    bbox_annotaiton = sv.BoxAnnotator()
    labl_annotation = sv.LabelAnnotator(smart_position=True)

    annotated_image = image.copy()
    annotated_image = mask_annotation.annotate(annotated_image, detections)
    annotated_image = bbox_annotaiton.annotate(annotated_image, detections)
    annotated_image = labl_annotation.annotate(annotated_image, detections, labels)
    annotated_image.thumbnail((800, 800))
    # annotated_image.show()
    save_path = os.path.join(r"output", f"{image_name}_annotated.jpg")
    annotated_image.save(save_path)

