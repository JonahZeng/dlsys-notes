# yolov5s 结构分析
这里特指coco数据集，输入是640x640

## backbone

## neck

## head (detect layer)
yolov5s 模型的检测头的输入有3个tensor，维度分别是:
- P3 `[bs, 128, 80, 80]`
- P4 `[bs, 256, 40, 40]`
- P5 `[bs, 512, 20, 20]`

在 Detect.forward(x) 中，训练与推理阶段的输出形态有所不同：

训练阶段（Training Mode）：

  直接返回上述 3 个张量组成的列表：`[[bs, 3, 80, 80, 85], [bs, 3, 40, 40, 85], [bs, 3, 20, 20, 85]]`，送入损失函数（CIoU Loss + BCE Loss）计算误差。

推理阶段（Eval Mode）：

  模型会对每个尺度的预测值执行 Sigmoid 映射和网格坐标解码（Grid Decoding），消除跨网格敏感度：
  - 中心点坐标：\\(b_x = (2 \cdot \sigma(t_x) - 0.5 + c_x) \times stride\\)，\\(b_y = (2 \cdot \sigma(t_y) - 0.5 + c_y) \times stride\\)
  - 宽高尺寸：\\(b_w = p_w \cdot (2 \cdot \sigma(t_w))^2\\)，\\(b_h = p_h \cdot (2 \cdot \sigma(t_h))^2\\)
  - 置信度与类别：\\(\text{conf} = \sigma(t_{obj})\\)，\\(\text{cls\_prob} = \sigma(t_{cls})\\)

  解码完成后，将三个尺度的预测框全部展平并在维度 1 上拼接：
  - P3 预测框数量：\\(3 \times 80 \times 80 = 19,200\\)
  - P4 预测框数量：\\(3 \times 40 \times 40 = 4,800\\)
  - P5 预测框数量：\\(3 \times 20 \times 20 = 1,200\\)

最终推理输出维度：`[B, 25200, 85]`，随后送入 NMS（非极大值抑制）过滤重叠框。

```python
def forward(self, x):
    z = []  # inference output
    # 3 层 anchor, 每一层有3个anchor(w, h)
    for i in range(self.nl):
        # x = [tensor P3, tensor P4, tensor P5]
        x[i] = self.m[i](x[i])  # 1x1 conv
        bs, _, ny, nx = x[i].shape
        # (bs,255,20,20) --> (bs,3,85,20,20) --> (bs,3,20,20,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =32
        # (bs,255,40,40) --> (bs,3,85,40,40) --> (bs,3,40,40,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =16
        # (bs,255,80,80) --> (bs,3,85,80,80) --> (bs,3,80,80,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =8
        x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        if not self.training:  # inference
            if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                # grid = [1, na, ny, nx, 2], each grid cell index - 0.5, 
                # anchor_grid = [1, na, ny, nx, 2], each anchor (w*h), unit: origin image pixel
                self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

            if isinstance(self, Segment):  # (boxes + masks)
                xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
            else:  # Detect (boxes only)
                # x[i] = [bs, 3, ny, nx, 85] --> [bs, 3, ny, nx, 85] --> [bs, 3, ny, nx, 2], [bs, 3, ny, nx, 2], [bs, 3, ny, nx, 81]
                xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                # (-inf, inf) sigmod -> (0, 1), x2 -> (0, 2), +(cell_idx-0.5) ->  (cell_idx-0.5, cell_idx+1.5)
                # * stride -> real img pix coordinate
                xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                # (-inf, inf) sigmod -> (0, 1), x2 -> (0, 2), **2 -> (0, 4), * anchor_grid(w, h) -> real w, h
                # wh shape = [bs, 3, ny, nx, 2]
                wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                # y shape = [bs, 3, ny, nx, 85]
                y = torch.cat((xy, wh, conf), 4)
            # [bs, 3*ny*nx, 85]
            # last z = [[bs, 3*ny*nx, 85], [bs, 3*ny*nx, 85], [bs, 3*ny*nx, 85]]
            z.append(y.view(bs, self.na * nx * ny, self.no))
    # torch.cat(z, 1) shape = [bs, 3*ny*nx+3*ny*nx+3*ny*nx, 85]
    return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)
```

###  NMS(非极大值抑制)
前面已经说到了检测头层，输出tensor: `[bs, 25200, 85]`，接下来需要对这25200个ROI框进行去重，注意这里的85表示`(x,y,w,h, obj_conf, cls0, cls1, ....)`，并且`x, y, w, h`都已经统一了单位，以原始输入640x640为坐标参照。
首先第一步，删除obj_conf置信度低于阈值的框：
```python
xc = prediction[..., 4] > conf_thres  # prediction shape = [bs, 25200, 85], 最后一个维度的第5列指的就是obj_conf
# xc shape = [bs, 25200]

for xi, x in enumerate(prediction):  # image index, image inference
    x = x[xc[xi]]  # confidence
    # x shape = [0~25200, 85], drop obj confidence < conf_thres
```
第二部， 把obj_conf乘到每一个分类置信度上：
```python
# Compute conf
x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf
```
第三步，计算ROI左上和右下角点坐标：
```python
box = xywh2xyxy(x[:, :4]) # shape = [0~25200, 4], 4表示 x0, y0, x1, y1
```
第四步，对每一个ROI框，只保留cls分值最大的那个得分
```python
conf, j = x[:, 5:mi].max(1, keepdim=True) # conf = [0~25200, 1], j = [0~25200, 1], 分别表示最大置信度，最大置信度对应的cls
x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres] # 再次合并起来，得到 [0~25200, 6]
```
第五步，根据置信度排序：
```python
x = x[x[:, 4].argsort(descending=True)]  # 仍然还是[0~25200, 6]
```
第六步，核心NMS，这里来的关键一步是对boxes坐标根据cls类别做偏移，这样的话，如果ROI框它的类别不同，那么它们之间的IOU就一定是0，不会被去重：
```python
# Batched NMS
c = x[:, 5:6] * (0 if agnostic else max_wh)  # 类别 * 7680
boxes, scores = x[:, :4] + c, x[:, 4]  # boxes 根据类别做偏移，置信度不变
i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
# NMS的算法如下，首先找到分值最高的box，然后计算其它box和它的IOU，如果IOU > thr, 则移除这些box，下一轮，从剩余的box（上一轮分值最高的那个box要排除掉）中找分最高的box，继续计算IOU，重复这个过程
# i表示去重后的box索引集合
if i.shape[0] > max_det:  # limit detections
    i = i[:max_det]
#默认关闭。开启后不是简单删框，而是把所有与保留框重叠的框按 IoU×分数加权平均，得到更平滑的框坐标，代价是速度慢。
if merge and (1 < n < 3E3):  # Merge NMS (boxes merged using weighted mean)
    # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
    iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
    # 这里的iou返回的(i, n) bool tensor，表示两两box的iou是否大于阈值
    weights = iou * scores[None]  # box weights， (i, n) * (n) 广播乘(i, n)
    # x0, y0, x1, y1加权平均计算
    x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
    if redundant:
        i = i[iou.sum(1) > 1]  # require redundancy
```
第七步，输出：
```python
output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs # 创建输出
for xi, x in enumerate(prediction):
    ....
    output[xi] = x[i] # i 是mask tensor, 结果shape = [0~25200, 6]
```

## 损失函数（CIoU Loss + BCE Loss）

