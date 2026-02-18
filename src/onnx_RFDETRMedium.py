from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights=r"output\checkpoint.pth")

model.export(output_dir=r"weights/RFDETRMedium_dog", simplify=True)