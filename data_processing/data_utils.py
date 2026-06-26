import numpy as np
import cv2

def read_all_frames(video_path):
    """Read all frames from a video file. Returns (frames_list, fps)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return [], None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps

def read_first_frame(video_path,):
    """
    Read the first frame from an MP4 video file with additional options.
    """
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return None, None
    
    # Read the first frame
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        return frame
    else:
        print("Error: Could not read first frame")
        return None

def sobel(img, mask, thresh = 50):
    '''Calculating the high-frequency map.'''
    H,W = img.shape[0], img.shape[1]
    img = cv2.resize(img,(256,256))
    mask = (cv2.resize(mask,(256,256)) > 0.5).astype(np.uint8)
    kernel = np.ones((5,5),np.uint8)
    mask = cv2.erode(mask, kernel, iterations = 2)
    
    Ksize = 3
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=Ksize)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=Ksize)
    sobel_X = cv2.convertScaleAbs(sobelx)
    sobel_Y = cv2.convertScaleAbs(sobely)
    scharr = cv2.addWeighted(sobel_X, 0.5, sobel_Y, 0.5, 0)
    scharr = np.max(scharr,-1) * mask    
    
    scharr[scharr < thresh] = 0.0
    scharr = np.stack([scharr,scharr,scharr],-1)
    scharr = (scharr.astype(np.float32)/255 * img.astype(np.float32) ).astype(np.uint8)
    scharr = cv2.resize(scharr,(W,H))
    return scharr


def get_bbox_from_mask(mask):
    h,w = mask.shape[0],mask.shape[1]

    if mask.sum() < 10:
        return 0,h,0,w
    rows = np.any(mask,axis=1)
    cols = np.any(mask,axis=0)
    y1,y2 = np.where(rows)[0][[0,-1]]
    x1,x2 = np.where(cols)[0][[0,-1]]
    return (y1,y2,x1,x2)

def _merge_close_bboxes(bboxes, merge_dist):
    """Iteratively merge bboxes whose gap <= merge_dist in both axes."""
    merged = True
    while merged:
        merged = False
        new_bboxes = []
        used = [False] * len(bboxes)
        for i in range(len(bboxes)):
            if used[i]:
                continue
            y1a, y2a, x1a, x2a = bboxes[i]
            for j in range(i + 1, len(bboxes)):
                if used[j]:
                    continue
                y1b, y2b, x1b, x2b = bboxes[j]
                x_gap = max(0, max(x1a, x1b) - min(x2a, x2b))
                y_gap = max(0, max(y1a, y1b) - min(y2a, y2b))
                if x_gap <= merge_dist and y_gap <= merge_dist:
                    y1a = min(y1a, y1b)
                    y2a = max(y2a, y2b)
                    x1a = min(x1a, x1b)
                    x2a = max(x2a, x2b)
                    used[j] = True
                    merged = True
            new_bboxes.append((y1a, y2a, x1a, x2a))
            used[i] = True
        bboxes = new_bboxes
    return bboxes

def get_bboxes_from_mask(mask, min_area=10, merge_dist=20):
    """Return a list of (y1, y2, x1, x2) bboxes, one per disconnected mask region.
    If merge_dist > 0, merge bboxes whose gap is within merge_dist pixels."""
    h, w = mask.shape[0], mask.shape[1]
    if mask.sum() < min_area:
        return [(0, h, 0, w)]

    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))

    bboxes = []
    for label in range(1, num_labels):
        component = (labels == label).astype(np.uint8)
        if component.sum() < min_area:
            continue
        rows = np.any(component, axis=1)
        cols = np.any(component, axis=0)
        y1, y2 = np.where(rows)[0][[0, -1]]
        x1, x2 = np.where(cols)[0][[0, -1]]
        bboxes.append((y1, y2, x1, x2))

    if not bboxes:
        return [(0, h, 0, w)]

    if merge_dist > 0:
        bboxes = _merge_close_bboxes(bboxes, merge_dist)

    return bboxes

def expand_image_mask(image, mask, ratio=1.4):
    h,w = image.shape[0], image.shape[1]
    H,W = int(h * ratio), int(w * ratio) 
    h1 = int((H - h) // 2)
    h2 = H - h - h1
    w1 = int((W -w) // 2)
    w2 = W -w - w1

    pad_param_image = ((h1,h2),(w1,w2),(0,0))
    pad_param_mask = ((h1,h2),(w1,w2))
    image = np.pad(image, pad_param_image, 'constant', constant_values=255)
    mask = np.pad(mask, pad_param_mask, 'constant', constant_values=0)
    return image, mask

def expand_bbox(mask,yyxx,ratio=[1.2,2.0], min_crop=0):
    y1,y2,x1,x2 = yyxx
    ratio = np.random.randint( ratio[0] * 10,  ratio[1] * 10 ) / 10
    H,W = mask.shape[0], mask.shape[1]
    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    h = ratio * (y2-y1+1)
    w = ratio * (x2-x1+1)
    h = max(h,min_crop)
    w = max(w,min_crop)

    x1 = int(xc - w * 0.5)
    x2 = int(xc + w * 0.5)
    y1 = int(yc - h * 0.5)
    y2 = int(yc + h * 0.5)

    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)

def box2squre(image, box):
    H,W = image.shape[0], image.shape[1]
    y1,y2,x1,x2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    h,w = y2-y1, x2-x1

    if h >= w:
        x1 = cx - h//2
        x2 = cx + h//2
    else:
        y1 = cy - w//2
        y2 = cy + w//2
    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)

def pad_to_square(image, pad_value = 255, random = False):
    H,W = image.shape[0], image.shape[1]
    if H == W:
        return image

    padd = abs(H - W)
    if random:
        padd_1 = int(np.random.randint(0,padd))
    else:
        padd_1 = int(padd / 2)
    padd_2 = padd - padd_1

    if H > W:
        pad_param = ((0,0),(padd_1,padd_2),(0,0))
    else:
        pad_param = ((padd_1,padd_2),(0,0),(0,0))

    image = np.pad(image, pad_param, 'constant', constant_values=pad_value)
    return image

def box_in_box(small_box, big_box):
    y1,y2,x1,x2 = small_box
    y1_b, _, x1_b, _ = big_box
    y1,y2,x1,x2 = y1 - y1_b ,y2 - y1_b, x1 - x1_b ,x2 - x1_b
    return (y1,y2,x1,x2 )

