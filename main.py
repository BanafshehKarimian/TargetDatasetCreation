import argparse
import torch
import os
from PST.experiments.net import Net, Vgg16
from PST.experiments import utils
from torch.autograd import Variable
import glob, os

def StyleTransfer_Sample(args):
    if not os.path.isdir(args.output_image):
        os.makedirs(args.output_image)

    jpg_files = glob.glob(f"{args.data_root}/*.jp*g")
    files_names = [os.path.basename(p) for p in jpg_files]

    style = utils.tensor_load_rgbimage(args.style_image, size=args.style_size)
    style = style.unsqueeze(0)    
    style = utils.preprocess_batch(style)
    style_model = Net(ngf=args.ngf)
    model_dict = torch.load(args.model_path)
    model_dict_clone = model_dict.copy()
    for key, value in model_dict_clone.items():
        if key.endswith(('running_mean', 'running_var')):
            del model_dict[key]
    style_model.load_state_dict(model_dict, False)
    if args.cuda:
        style_model.cuda()
        style = style.cuda()
    style_v = Variable(style)
    style_model.setTarget(style_v)

    for i in range(0, len(jpg_files), args.batch_size):
        batch_imgs = jpg_files[i:i + args.batch_size]
        batch_names = files_names[i:i + args.batch_size]
        content_image = [utils.tensor_load_rgbimage(img, size=args.content_size, keep_asp=True) for img in batch_imgs]
        content_image = torch.stack(content_image)
        
        if args.cuda:
            content_image = content_image.cuda()
        
        content_image = Variable(utils.preprocess_batch(content_image))

        output = style_model(content_image)
        for name in batch_names:
            utils.tensor_save_bgrimage(output.data[0], f"{args.output_image}/{name}", args.cuda)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default = "StyleTransfer", choices=["AnimeGANv2", "StyleTransfer"])
    parser.add_argument("--batch-size", type = int, default=1)
    parser.add_argument("--ngf", type=int, default=128,
            help="number of generator filter channels, default 128")
    parser.add_argument("--data-root", type=str, default=None,
            help="path to folder image you want to stylize")
    parser.add_argument("--style-image", type=str, default=None,
            help="path to style-image")
    parser.add_argument("--content-size", type=int, default=512,
            help="factor for scaling down the content image")
    parser.add_argument("--style-size", type=int, default=512,
            help="size of style-image, default is the original size of style image")
    parser.add_argument("--output-image", type=str, default="output.jpg",
            help="path for saving the output image")
    parser.add_argument("--model-path", type=str, default=None,
            help="saved model to be used for stylizing the image")
    parser.add_argument("--cuda", type=int, default=1,
            help="set it to 1 for running on GPU, 0 for CPU")    

    args = parser.parse_args()
    if args.model in ["StyleTransfer"]:
        StyleTransfer_Sample(args)