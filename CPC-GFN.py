"""异步电机故障诊断。用法：python motor_pair_fusion_2000.py --csv "电流与振动_原始数据.csv"
依赖：torch、numpy、pandas、PyWavelets、scikit-learn。适用 Python 3.9+。
"""
import argparse
import copy
import itertools
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

EPS = 1e-10


def read_record(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    time = df["时间(s)"].to_numpy()
    steps = np.diff(time)
    dt = np.median(steps)
    if dt <= 0 or not np.allclose(steps, dt, rtol=1e-4, atol=1e-10):
        raise ValueError("请检查时间列是否严格递增且等间隔采样")
    names = [s[:-2] for s in df.columns if s.endswith("电流")]
    if len(names) != 7 or any(s + "振动" not in df for s in names):
        raise ValueError("需要七组同名前缀的电流、振动列")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("数据中含缺失值或无穷值")
    return df, names, 1 / dt


def features(current, vibration, fs):
    """
    CPC-GFN 双分支特征提取

    电流分支：
    1. 多频段FFT幅值谱
    2. 电流有效值
    3. 波峰因子
    4. 峭度

    振动分支：
    1. db4四层小波包分解
    2. 子频带平均能量
    3. 子频带相对能量
    4. 子频带局部RMS时序特征
    """

    # ==========================================
    # 1. 输入数据处理
    # ==========================================

    current = np.asarray(current, dtype=np.float64)
    vibration = np.asarray(vibration, dtype=np.float64)

    N = len(current)

    if N != 2000 or len(vibration) != 2000:
        raise ValueError(
            "电流和振动信号的窗口长度必须为2000点"
        )

    if not np.isclose(fs, 50000, rtol=1e-6):
        raise ValueError(
            f"当前采样频率为{fs:.2f} Hz，"
            "本方案要求采样频率为50000 Hz"
        )

    # ==========================================
    # 2. 电流信号预处理
    # ==========================================

    # 去除直流分量
    current = current - np.mean(current)

    # Hann窗
    taper = np.hanning(N)

    # 加窗处理
    current_windowed = current * taper

    # ==========================================
    # 3. FFT单边幅值谱
    # ==========================================

    fft_result = np.fft.rfft(current_windowed)

    amp = 2.0 * np.abs(fft_result) / np.sum(taper)

    # 修正直流及奈奎斯特频率幅值
    amp[0] *= 0.5
    amp[-1] *= 0.5

    # FFT频率间隔
    df = fs / N

    # ==========================================
    # 4. 三频段电流频谱特征提取
    # ==========================================

    # 根据实际训练集电流频谱分析选取候选频段
    frequency_bands = [
        (25, 425),
        (7800, 8200),
        (14200, 14600)
    ]

    spectrum_list = []

    for f_low, f_high in frequency_bands:

        # 频率转换为FFT索引
        idx_low = int(round(f_low / df))
        idx_high = int(round(f_high / df))

        # 提取原始FFT频谱点，包含两个端点
        band_spectrum = amp[idx_low:idx_high + 1]

        # 检查每个频段的维度
        if len(band_spectrum) != 17:
            raise ValueError(
                f"频段{f_low}-{f_high} Hz的"
                f"频谱点数为{len(band_spectrum)}，"
                "应为17"
            )

        spectrum_list.append(band_spectrum)

    # 构建3×17电流频谱矩阵
    local = np.stack(spectrum_list, axis=0)

    # 对数变换
    local = np.log(np.maximum(local, EPS))

    # ==========================================
    # 5. 电流时域统计特征提取
    # ==========================================

    # 5.1 电流有效值 RMS
    rms = np.sqrt(np.mean(current ** 2))

    # 5.2 波峰因子 Crest Factor
    crest_factor = (
        np.max(np.abs(current))
        / max(rms, EPS)
    )

    # 5.3 峭度 Kurtosis
    kurtosis = (
        np.mean(current ** 4)
        / max(np.mean(current ** 2) ** 2, EPS)
    )

    # 构建3维统计特征
    stats = np.array(
        [
            rms,
            crest_factor,
            kurtosis
        ],
        dtype=np.float64
    )

    # 对数变换
    stats = np.log(np.maximum(stats, EPS))

    # ==========================================
    # 6. 振动信号预处理
    # ==========================================

    vibration = vibration - np.mean(vibration)

    # ==========================================
    # 7. 四层小波包分解
    # ==========================================

    wp = pywt.WaveletPacket(
        data=vibration,
        wavelet="db4",
        mode="periodization",
        maxlevel=4
    )

    # 按照频率顺序获取16个子频带
    nodes = wp.get_level(4, order="freq")

    coeff = np.stack(
        [node.data for node in nodes],
        axis=0
    )

    # ==========================================
    # 8. 小波包能量特征
    # ==========================================

    # 各子频带平均能量
    energy = np.mean(coeff ** 2, axis=1)

    # 各子频带相对能量
    relative = energy / max(np.sum(energy), EPS)

    # 构建32维能量特征
    energy_features = np.concatenate(
        [
            np.log(energy + EPS),
            relative
        ],
        axis=0
    )

    # ==========================================
    # 9. 局部时序RMS特征
    # ==========================================

    # 将各子频带系数划分为32个短帧
    frames = np.array_split(
        coeff,
        32,
        axis=1
    )

    # 计算各短帧RMS
    envelope = np.stack(
        [
            np.sqrt(
                np.mean(frame ** 2, axis=1)
            )
            for frame in frames
        ],
        axis=1
    )

    # 对数变换
    envelope = np.log(envelope + EPS)

    # ==========================================
    # 10. 输出特征维度检查
    # ==========================================

    assert local.shape == (3, 17)
    assert stats.shape == (3,)
    assert envelope.shape == (16, 32)
    assert energy_features.shape == (32,)

    # 检查异常数值
    for feature in [
        local,
        stats,
        envelope,
        energy_features
    ]:
        if not np.all(np.isfinite(feature)):
            raise ValueError("特征提取过程中出现异常数值")

    # ==========================================
    # 11. 返回双分支特征
    # ==========================================

    return (
        local,
        stats,
        envelope,
        energy_features
    )

def make_sets(df, names, fs):
    window = 2000
    sets = []
    normalizers = []
    left = 0
    for split, (count, hop) in enumerate([(700, 500), (200, 2000), (100, 2000)]):
        starts = range(left, left + count * hop, hop)
        right = starts[-1] + window
        if right > len(df):
            raise ValueError("每种工况至少需要951500个同步采样点")
        left = right
        rows, ids, times = [], [], []
        for label, name in enumerate(names):
            i = df[name + "电流"].to_numpy()
            v = df[name + "振动"].to_numpy()
            for start in starts:
                sl = slice(start, start + window)
                rows.append(features(i[sl], v[sl], fs))
                ids.append(label)
                times.append(df["时间(s)"].iat[start])
        tensors = []
        for j, values in enumerate(zip(*rows)):
            x = np.asarray(values, dtype=np.float32)
            if split == 0:
                # 子带时序沿窗口及帧维估计，每个子带共享一组统计量。
                axes = (0, 2) if j == 2 else 0
                mu = x.mean(axis=axes, keepdims=True)
                sd = x.std(axis=axes, keepdims=True).clip(min=1e-5)
                normalizers.append((torch.from_numpy(mu), torch.from_numpy(sd)))
            mu, sd = normalizers[j]
            tensors.append((torch.from_numpy(x) - mu) / sd)
        sets.append((TensorDataset(*tensors, torch.tensor(ids)), times))
    return sets, normalizers


class PairFusion(nn.Module):
    def __init__(self, classes):
        super().__init__()
        # 三个电流谱段分别通过同一套卷积核，保留各自的谐波身份。
        self.spec = nn.Sequential(nn.Conv1d(1, 8, 3, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.current = nn.Sequential(nn.Linear(3 * 32 + 3, 32), nn.LayerNorm(32), nn.GELU())
        self.temporal = nn.Sequential(nn.Conv1d(16, 24, 5, padding=2), nn.GELU(),
                                      nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.vibration = nn.Sequential(nn.Linear(24 * 4 + 32, 32), nn.LayerNorm(32), nn.GELU())
        pairs = torch.tensor(list(itertools.combinations(range(classes), 2)))
        self.register_buffer("pairs", pairs)
        incidence = F.one_hot(pairs[:, 0], classes) - F.one_hot(pairs[:, 1], classes)
        self.register_buffer("vote", incidence.float() / (classes - 1))
        self.embedding = nn.Parameter(torch.randn(len(pairs), 8) * 0.1)
        self.gate = nn.Sequential(nn.Linear(72, 24), nn.GELU(), nn.Linear(24, 2))
        self.weight = nn.Parameter(torch.empty(len(pairs), 64))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(len(pairs)))

    def forward(self, local, stats, envelope, energy):
        batch = len(stats)
        spectral = self.spec(local.reshape(-1, 1, local.size(-1))).reshape(batch, -1)
        i = self.current(torch.cat([spectral, stats], dim=1))
        v = self.vibration(torch.cat([self.temporal(envelope), energy], dim=1))
        both = torch.cat([i, v], 1)[:, None].expand(-1, len(self.pairs), -1)
        codes = self.embedding[None].expand(batch, -1, -1)
        alpha = self.gate(torch.cat([both, codes], -1)).softmax(-1)
        fused = torch.cat([alpha[:, :, :1] * i[:, None], alpha[:, :, 1:] * v[:, None]], -1)
        scores = (fused * self.weight).sum(-1) + self.bias
        return scores @ self.vote, scores, alpha


def objective(net, logits, scores, y):
    positive = y[:, None] == net.pairs[:, 0]
    valid = positive | (y[:, None] == net.pairs[:, 1])
    pair_loss = F.binary_cross_entropy_with_logits(scores[valid], positive[valid].float())
    return F.cross_entropy(logits, y) + 0.5 * pair_loss


@torch.no_grad()
def evaluate(net, data, device):
    net.eval()
    x = [t.to(device) for t in data.tensors]
    logits, scores, gates = net(*x[:-1])
    return (objective(net, logits, scores, x[-1]).item(),
            logits.softmax(1).cpu().numpy(), gates.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("电流与振动_原始数据.csv"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("motor_results"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 必须为正整数")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    df, names, fs = read_record(args.csv)
    sets, normalizers = make_sets(df, names, fs)
    del df
    (train, _), (val, _), (test, times) = sets
    print(f"设备 {device} | 采样率 {fs:.1f} Hz | 训练/验证/测试窗口 {len(train)}/{len(val)}/{len(test)}")
    net = PairFusion(len(names)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    batches = DataLoader(train, batch_size=32, shuffle=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        for batch in batches:
            *x, y = [t.to(device) for t in batch]
            opt.zero_grad()
            logits, scores, _ = net(*x)
            loss = objective(net, logits, scores, y)
            loss.backward()
            opt.step()
        val_loss, p, _ = evaluate(net, val, device)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}  val_loss={val_loss:.4f}  val_acc={np.mean(p.argmax(1) == val.tensors[-1].numpy()):.3f}")
    net.load_state_dict(best_state)
    _, prob, gates = evaluate(net, test, device)
    y = test.tensors[-1].numpy()
    pred = prob.argmax(1)
    labels = np.arange(len(names))
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    mat = pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=names, columns=names)
    mat.to_csv(out / "confusion_matrix.csv", index_label="真实类别/预测类别", encoding="utf-8-sig")
    report = classification_report(y, pred, labels=labels, target_names=names, zero_division=0,
                                   digits=4)
    print(f"最佳验证轮次 {best_epoch} | 测试准确率 {accuracy_score(y, pred):.4f}\n{report}")
    (out / "report.txt").write_text(f"best_epoch={best_epoch}\n{report}", encoding="utf-8")
    table = pd.DataFrame(prob, columns=["概率_" + name for name in names])
    table.insert(0, "预测类别", np.asarray(names)[pred])
    table.insert(0, "真实类别", np.asarray(names)[y])
    table.insert(0, "窗口起点(s)", times)
    table.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    records = []
    for k, (a, b) in enumerate(net.pairs.cpu().tolist()):
        for idx in range(len(y)):
            records.append([idx, times[idx], names[y[idx]], names[a], names[b], *gates[idx, k]])
    pd.DataFrame(records, columns=["测试窗口编号", "窗口起点(s)", "真实类别", "类别A", "类别B",
                                   "电流权重", "振动权重"]).to_csv(out / "pair_gates.csv", index=False, encoding="utf-8-sig")
    torch.save(dict(model=net.cpu().state_dict(), normalizers=normalizers, classes=names,
                    sampling_rate=fs, best_epoch=best_epoch, seed=args.seed), out / "best_model.pt")
    print("结果目录", out.resolve())


if __name__ == "__main__":
    main()
