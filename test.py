import requests

# 上传的图像文件
image_file = "./clothing.jpg"

# 构造请求URL
#url = "http://localhost:9000/segment"
url = "http://localhost/segment"

# 发送POST请求并获取响应
files = {"image": open(image_file, "rb")}
response = requests.post(url, files=files)

# 解析响应
if response.status_code == 200:
    data = response.json()
    segmented_images = data.get("segmented_images", [])

    print(segmented_images[0])
else:
    print("Error:", response.text)
