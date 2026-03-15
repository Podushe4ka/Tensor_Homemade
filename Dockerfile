FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

RUN apt-get update
RUN apt-get install -y opencl-headers ocl-icd-opencl-dev ocl-icd-libopencl1 nvidia-opencl-dev clinfo pocl-opencl-icd
RUN apt-get install -y git cmake build-essential gdb clang-format vim htop nvtop wget unzip
RUN apt-get install -y libopenblas-dev libeigen3-dev libtbb-dev libbenchmark-dev catch2 pybind11-dev
RUN apt-get install -y python3-dev python3-pip

RUN wget --no-verbose https://download.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.8.0%2Bcu128.zip -O /libtorch.zip
RUN unzip /libtorch.zip -d /opt/
RUN rm /libtorch.zip

COPY highway-install.sh /highway-install.sh
RUN chmod +x /highway-install.sh
RUN /highway-install.sh

RUN mkdir -p /datasets/MNIST
RUN wget --no-verbose https://github.com/mrgloom/MNIST-dataset-in-different-formats/raw/refs/heads/master/data/Original%20dataset/train-images.idx3-ubyte -O /datasets/MNIST/train-images-idx3-ubyte
RUN wget --no-verbose https://github.com/mrgloom/MNIST-dataset-in-different-formats/raw/refs/heads/master/data/Original%20dataset/train-labels.idx1-ubyte -O /datasets/MNIST/train-labels-idx1-ubyte

RUN pip install torch torchvision onnx onnxscript --break-system-packages

COPY trt-install.sh /trt-install.sh
RUN chmod +x /trt-install.sh
RUN /trt-install.sh
