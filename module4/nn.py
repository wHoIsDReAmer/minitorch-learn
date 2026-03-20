"""
Module 4: Networks - Neural Network Layers

Conv, Pooling 등 신경망 레이어를 구현합니다.
최종적으로 MNIST 같은 이미지 분류 문제를 풀 수 있습니다.

핵심 개념:
- Conv1d/Conv2d: 합성곱 연산
- avgpool2d/maxpool2d: 풀링 연산
- softmax/logsoftmax: 출력층 활성화
- dropout: 정규화 기법

TODO: 각 함수를 구현하세요.
"""

from __future__ import annotations


def conv1d(input, weight):
    """1D 합성곱

    input: (batch, in_channels, width)
    weight: (out_channels, in_channels, kernel_width)
    output: (batch, out_channels, output_width)
    """
    raise NotImplementedError("TODO")


def conv2d(input, weight):
    """2D 합성곱

    input: (batch, in_channels, height, width)
    weight: (out_channels, in_channels, kernel_height, kernel_width)
    output: (batch, out_channels, output_height, output_width)
    """
    raise NotImplementedError("TODO")


def avgpool2d(input, kernel_size):
    """2D 평균 풀링"""
    raise NotImplementedError("TODO")


def maxpool2d(input, kernel_size):
    """2D 최대 풀링"""
    raise NotImplementedError("TODO")


def softmax(input, dim):
    """소프트맥스: exp(x_i) / sum(exp(x_j))"""
    raise NotImplementedError("TODO")


def logsoftmax(input, dim):
    """로그 소프트맥스: log(softmax(x))

    수치 안정성을 위해 직접 구현하세요 (log-sum-exp trick).
    """
    raise NotImplementedError("TODO")


def dropout(input, rate, is_training=True):
    """드롭아웃: 학습 시 rate 확률로 뉴런을 비활성화"""
    raise NotImplementedError("TODO")
