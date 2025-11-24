# samples/kidney_glom/batch_infer_kidney_glom.py
#
# 對 datasets/kidney_glom/images 底下所有 PNG 做腎絲球推論，
# 並把結果存到 datasets/kidney_glom/results/

import os
import sys
import numpy as np
import skimage.io
import matplotlib.pyplot as plt
from skimage.measure import find_contours
from mrcnn import visualize

# ---- 路徑設定 ---- #
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT_DIR)

from mrcnn import model as modellib, visualize
from kidney_glom import KidneyInferenceConfig, DATASET_DIR

# 輸入/輸出資料夾
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
RESULT_DIR = os.path.join(DATASET_DIR, "results")

# TODO: 這裡請改成你真正的權重檔路徑（和 infer_kidney_glom.py 用同一個）
WEIGHTS_PATH = r"C:\Users\Ding\maskRcnn\Mask_RCNN\logs\kidney_glom20251120T2054\mask_rcnn_kidney_glom_0030.h5"

# 只畫 mask 的輪廓，不畫填滿、不畫 bbox 方框。
def show_instances_outline(image, boxes, masks, class_ids, class_names, scores=None, ax=None):
    """
    只畫 mask 的輪廓，不畫填滿、不畫 bbox 方框。
    """
    if ax is None:
        _, ax = plt.subplots(1, figsize=(10, 10))

    ax.imshow(image)
    N = masks.shape[-1]
    colors = visualize.random_colors(N)

    for i in range(N):
        color = colors[i]
        m = masks[:, :, i]

        # padding 避免邊界問題
        padded = np.zeros((m.shape[0] + 2, m.shape[1] + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = m.astype(np.uint8)

        # 找輪廓
        contours = find_contours(padded, 0.5)
        for verts in contours:
            verts = np.fliplr(verts) - 1  # (row, col) -> (x, y)
            ax.plot(verts[:, 0], verts[:, 1], linewidth=2, color=color)

        # 畫文字 label（放在 bbox 左上角附近）
        if scores is not None:
            class_id = class_ids[i]
            label = class_names[class_id]
            score = scores[i]
            y1, x1, y2, x2 = boxes[i]
            caption = f"{label} {score:.3f}"
            ax.text(x1, y1 - 2, caption,
                    color="w", size=11, backgroundcolor="none")

    ax.axis("off")
    return ax
def main():
    print("ROOT_DIR   :", ROOT_DIR)
    print("DATASET_DIR:", DATASET_DIR)
    print("IMAGES_DIR :", IMAGES_DIR)
    print("RESULT_DIR :", RESULT_DIR)
    print("WEIGHTS    :", WEIGHTS_PATH)

    if not os.path.exists(WEIGHTS_PATH):
        print("[ERROR] 找不到權重檔:", WEIGHTS_PATH)
        return

    os.makedirs(RESULT_DIR, exist_ok=True)

    # 建立 inference model
    config = KidneyInferenceConfig()
    model = modellib.MaskRCNN(mode="inference",
                              config=config,
                              model_dir=os.path.join(ROOT_DIR, "logs"))
    model.load_weights(WEIGHTS_PATH, by_name=True)

    # 準備 class 名稱
    class_names = ["BG", "glomerulus"]

    # 找出所有 PNG
    filenames = [f for f in os.listdir(IMAGES_DIR)
                 if f.lower().endswith(".png")]
    filenames.sort()

    if not filenames:
        print("[WARN] 在資料夾裡找不到任何 PNG：", IMAGES_DIR)
        return

    print("Found {} images.".format(len(filenames)))

    for idx, fname in enumerate(filenames, 1):
        image_path = os.path.join(IMAGES_DIR, fname)
        print("\n[{}/{}] Processing {}".format(idx, len(filenames), image_path))

        image = skimage.io.imread(image_path)

        # 確保是 RGB 三通道
        if image.ndim == 2:
            image = np.stack((image,) * 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]

        # 做推論
        results = model.detect([image], verbose=0)
        r = results[0]

        # 顯示並存圖到 RESULT_DIR
        fig, ax = plt.subplots(1, figsize=(10, 10))
        show_instances_outline(
            image, r["rois"], r["masks"], r["class_ids"],
            class_names, r["scores"], ax=ax
        )

        base = os.path.splitext(fname)[0]
        out_path = os.path.join(RESULT_DIR, base + "_maskrcnn_result.png")
        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)

        print("Saved:", out_path)


if __name__ == "__main__":
    main()
