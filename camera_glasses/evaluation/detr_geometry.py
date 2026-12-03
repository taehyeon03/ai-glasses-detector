"""DETR boxes use normalized coordinates of the unpadded input image."""


def source_box(box,size,origin=(0,0)):
    cx,cy,w,h=box;width,height=size;ox,oy=origin
    return [ox+max(0,(cx-w/2)*width),oy+max(0,(cy-h/2)*height),
            ox+min(width,(cx+w/2)*width),oy+min(height,(cy+h/2)*height)]
