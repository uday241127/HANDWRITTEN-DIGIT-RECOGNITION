from PIL import Image,ImageOps
import numpy as np
import torch

def preprocess_image(image):
    gray_img=image.convert("L")
    bbox=gray_img.getbbox()
    if bbox is None:
        return torch.zeros((1,1,28,28))

    digit=gray_img.crop(bbox)

    w,h=digit.size
    scale=20/max(w,h)

    new_w=max(1,round(w*scale))
    new_h=max(1,round(h*scale))
    digit=digit.resize((new_w,new_h),Image.Resampling.LANCZOS)

    canvas=Image.new("L",(28,28),0)

    x=(28-new_w)//2
    y=(28-new_h)//2

    canvas.paste(digit,(x,y))
    img_array=np.array(canvas,dtype=np.float32)/225.0
    tensor=torch.from_numpy(img_array)
    tensor=tensor.unsqueeze(0).unsqueeze(0)

    return tensor
