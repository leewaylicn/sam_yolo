from flask import Flask, request, jsonify
import torch
import cv2
import matplotlib.pyplot as plt
import PIL.Image as Image
import numpy as np
import supervision as sv

from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
from efficientvit.sam_model_zoo import create_sam_model

#import yolo_world

import numpy as np
import base64
import torch
from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import Runner
from mmengine.runner.amp import autocast
from mmyolo.registry import RUNNERS
from torchvision.ops import nms

import tempfile
import os


#if __name__ == "__main__":
    # load config
cfg = Config.fromfile(
        #"./YOLO-World/configs/pretrain/yolo_world_l_t2i_bn_2e-4_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py"
        "./yolo_world_l_t2i_bn_2e-4_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py"
)
cfg.work_dir = "."
cfg.load_from = "yolow-v8_l_clipv2_frozen_t2iv2_bn_o365_goldg_pretrain.pth"
runner = Runner.from_cfg(cfg)
runner.call_hook("before_run")
runner.load_or_resume()
pipeline = cfg.test_dataloader.dataset.pipeline
runner.pipeline = Compose(pipeline)
runner.model.eval()


app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

bounding_box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)
MASK_ANNOTATOR = sv.MaskAnnotator()

sam = EfficientViTSamPredictor(
    create_sam_model(name="l0", weight_url="l0.pt").to(device).eval()
)

class_names = ("clothing")

def run_image(
        runner,
        input_image,
        max_num_boxes=10,
        score_thr=0.05,
        nms_thr=0.5,
        output_image="output.png",
):
    texts = [[t.strip()] for t in class_names.split(",")] + [[" "]]
    data_info = runner.pipeline(dict(img_id=0, img_path=input_image,
                                     texts=texts))

    data_batch = dict(
        inputs=data_info["inputs"].unsqueeze(0),
        data_samples=[data_info["data_samples"]],
    )

    with autocast(enabled=False), torch.no_grad():
        output = runner.model.test_step(data_batch)[0]
        runner.model.class_names = texts
        pred_instances = output.pred_instances

    keep_idxs = nms(pred_instances.bboxes, pred_instances.scores, iou_threshold=nms_thr)
    pred_instances = pred_instances[keep_idxs]
    pred_instances = pred_instances[pred_instances.scores.float() > score_thr]

    if len(pred_instances.scores) > max_num_boxes:
        indices = pred_instances.scores.float().topk(max_num_boxes)[1]
        pred_instances = pred_instances[indices]
    output.pred_instances = pred_instances

    pred_instances = pred_instances.cpu().numpy()
    detections = sv.Detections(
        xyxy=pred_instances['bboxes'],
        class_id=pred_instances['labels'],
        confidence=pred_instances['scores']
    )

    labels = [
        f"{class_names} {confidence:0.2f}"
        for class_id, confidence
        in zip(detections.class_id, detections.confidence)
    ]

    # Segmentation.
    image = cv2.imread(input_image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    sam.set_image(image, image_format="RGB")
    masks = []
    for xyxy in detections.xyxy:
        mask, _, _ = sam.predict(box=xyxy, multimask_output=False)
        masks.append(mask.squeeze())
    detections.mask = np.array(masks)
    #print("masks shaped as", detections.mask.shape)    
    
    # Create a figure with subplots for each mask
    num_masks = len(detections.mask)
    fig, axs = plt.subplots(1, num_masks, figsize=(20, 5))
    
    segmented_images = []
    # Iterate over the masks and display them
    for i, mask in enumerate(detections.mask):
        # Convert the mask to a boolean mask
        bool_mask = mask.astype(bool)
        
        # Create a new image with the mask applied and background removed
        #mask_image = np.zeros_like(image, dtype=np.uint8)
        mask_image = np.ones_like(image, dtype=np.uint8) * 255
        mask_image[bool_mask] = image[bool_mask]
        
        # Find the bounding box coordinates
        rows = np.any(bool_mask, axis=1)
        cols = np.any(bool_mask, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # Extract the bounding box region from the original image
        cropped_mask_image = mask_image[rmin:rmax+1, cmin:cmax+1]
        
        output_file = f'mask_{i+1}.jpg'
        cv2.imwrite(output_file, cv2.cvtColor(cropped_mask_image, cv2.COLOR_RGB2BGR))
        
        segmented_images.append(output_file)

    return detections, segmented_images

def log_request_details(req):
    # 打印请求头
    print("\nRequest Headers:")
    for header, value in req.headers.items():
        print(f"{header}: {value}")

    # 打印表单数据
    print("\nForm Data:")
    for key, value in req.form.items():
        print(f"{key}: {value}")

    # 打印请求文件
    print("\nFiles:")
    for filename, file in req.files.items():
        print(f"{filename}: {file.filename}")

    # 打印查询参数
    print("\nQuery Parameters:")
    for key, value in req.args.items():
        print(f"{key}: {value}")

    # 打印JSON数据
    if req.is_json:
        print("\nJSON Data:")
        json_data = req.get_json()
        for key, value in json_data.items():
            print(f"{key}: {value}")
    else:
        print("\nRequest is not in JSON format")

@app.route("/segment", methods=["POST"])
def segment_clothes():
    print("qqqqqq")
    log_request_details(request);

    if "image" not in request.files:
        return jsonify({"error": "No image found."}), 400
    
    image_file = request.files["image"]
    print(f"Received file: {image_file}")
    print(f"Filename: {image_file.filename}")
    print(f"Content-Type: {image_file.content_type}")
    # Read the input image from the request
    #image = Image.open(request.files["image"])
    #image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    file_content = image_file.read()
    print(f"File content size: {len(file_content)} bytes")
    
    if len(file_content) == 0:
        raise ValueError("File content is empty")

    # Save the input image to a temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    with open(temp_file.name, 'wb') as f:
        f.write(file_content)
    print(f"Image saved to temporary file: {temp_file.name}")

    # Verify that the file is not empty
    file_size = os.path.getsize(temp_file.name)
    print(f"Temporary file size: {file_size} bytes")
    if file_size == 0:
        raise ValueError("Saved file is empty")

    
    # Perform object detection and segmentation
    detections, segmented_images = run_image(runner,temp_file.name)
    print(detections)
    
    # Delete the temporary file
    temp_file.close()
    os.remove(temp_file.name)
    
    '''
    # Save segmented images and return their paths
    segmented_image_paths = []
    for i, segmented_image in enumerate(segmented_images):
        output_file = f"segment_{i+1}.jpg"
        cv2.imwrite(output_file, segmented_image)
        segmented_image_paths.append(output_file)
    '''

    # Save segmented images as base64 strings
    segmented_images_base64 = []
    for i, segmented_image in enumerate(segmented_images):
        print(segmented_image)
        image = cv2.imread(segmented_image)
        _, encoded_image = cv2.imencode(".jpg", image)
        base64_image = base64.b64encode(encoded_image).decode("utf-8")
        segmented_images_base64.append(base64_image)
    
    # Prepare the response data including masks, class names, and confidences
    response_data = []
    for i, (box, mask, class_id, confidence) in enumerate(zip(detections.xyxy, detections.mask, detections.class_id, detections.confidence)):
        #mask_list = mask.tolist()  # Convert numpy array to list
        box_list = box.tolist()
        print(box)
        response_data.append({
            "segmented_image": segmented_images_base64[i],
            #"mask_image": mask_list,
            "bbox": box_list, 
            "class_name": class_names[class_id],
            "confidence": f"{confidence:.2f}"
        })

    
    return jsonify({"segmented_images": response_data}), 200
    #return jsonify({"segmented_images": segmented_images}), 200

if __name__ == "__main__":
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    app.run(host='0.0.0.0',port=9000,debug=True)
