import segmentation_models_pytorch as smp

def get_model():
    # U-Net with a ResNet-34 encoder pretrained on ImageNet
    model = smp.Unet(
        encoder_name="resnet34",        # choose encoder
        encoder_weights="imagenet",     # use pretrained weights
        in_channels=3,                  # RGB input
        classes=1,                      # 1 output channel for binary segmentation
        activation=None                 # no sigmoid, let loss handle it
    )
    return model
