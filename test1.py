import requests

# 上传的图像文件
image_file = "./clothing.jpg"

# 构造请求URL
url = "http://localhost:9000/segment"

print("=====")
# 使用with语句确保文件在发送请求后正确关闭
with open(image_file, "rb") as f:
    files = {"image": f}
    # 发送POST请求并获取响应
    response = requests.post(url, files=files)

# 解析响应
#if response.status_code == 200:
    data = response.json()
    #print(data)
    segmented_images = data.get("segmented_images", [])
    #print(segmented_images)
    
    # 遍历所有分割结果并打印详细信息
    for image_data in segmented_images:
        masked_image = image_data.get('masked_image')
        mask_image = image_data.get('mask_image')
        class_name = image_data.get('class_name')
        confidence = image_data.get('confidence')

        print(f"Class Name: {class_name}, Confidence: {confidence}")
        #print(f"Masked Image (Base64): {masked_image[:10]}...")  # 打印部分Base64字符串
        #print(f"Mask Image (Base64): {mask_image[:10]}...")  # 打印部分Base64字符串
#else:
#    print("Error:", response.text)

