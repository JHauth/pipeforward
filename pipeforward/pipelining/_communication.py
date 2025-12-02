from typing import Tuple
import torch
import torch.distributed as dist

from pipeforward.benchmark.benchmark_manager import Benchmark

# Collect all torch dtypes
all_dtypes = [v for v in torch.__dict__.values() if isinstance(v, torch.dtype)]

# Sort by name for consistency
all_dtypes.sort(key=lambda x: str(x))

# Create mapping to integers
dtype_to_int = {dtype: i for i, dtype in enumerate(all_dtypes)}
int_to_dtype = {i: dtype for dtype, i in dtype_to_int.items()}


METADATA_TENSOR_LEN = 100
METADATA_TENSOR_DTYPE = torch.int32
PLACEHOLDER_VALUE = 1


def send_tensor(tensor: torch.Tensor, dst: int, name="", debug=False):
    """
    Wrapper for sending a tensor P2P

    Args:
        tensor (torch.Tensor): tensor to send to destination
        dst (int): Rank of destination
        name (str, optional): Name that is shown in debug message for this send operation
        debug (bool, optional): Whether to print debug message for this send operation. Defaults to False
    """
    tensor = tensor.contiguous()
    if debug:
        print(
            f"[{dist.get_rank()}]: ({name}) sending tensor of size {tensor.shape}, dtype {tensor.dtype} to {dst}"
        )
    dist.send(tensor, dst=dst)

    if debug:
        print(
            f"[{dist.get_rank()}]: ({name}) send tensor of size {tensor.shape}, dtype {tensor.dtype} to {dst}"
        )


def recv_tensor(
    size: Tuple[int, ...],
    dtype: torch.dtype,
    src: int,
    device: torch.device,
    name="",
    debug=False,
) -> torch.Tensor:
    """
    Wrapper for receiving a tensor P2P

    Args:
        size (Tuple[int,...]): Size of the tensor to receive
        dtype (torch.dtype): Expected dtype of the tensor to receive
        src (int): Rank of source
        device (torch.device): Device on which the tensor should live
        name (str, optional): Name that is shown in debug message for this receive operation
        debug (bool, optional): Whether to print debug message for this receive operation. Defaults to False

    Returns:
        (torch.Tensor): Received tensor
    """
    tensor = torch.zeros(size, dtype=dtype).to(device=device)

    if debug:
        print(
            f"[{dist.get_rank()}]: ({name}) receiving tensor of size {size}, dtype {dtype} from {src}"
        )
    dist.recv(tensor, src=src)

    if debug:
        print(
            f"[{dist.get_rank()}]: ({name}) received tensor of size {tensor.shape}, dtype {tensor.dtype} from {src}"
        )

    return tensor


def create_metadata_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Create a metadata tensor encoding dtype and shape of a tensor into a vector

    Args:
        tensor (torch.Tensor): Tensor from which to create metadata

    Returns:
        torch.Tensor: Metadata as 1d vector
    """
    metadata_tensor = torch.zeros(METADATA_TENSOR_LEN, dtype=METADATA_TENSOR_DTYPE)
    metadata_tensor[0] = dtype_to_int[tensor.dtype]
    metadata_tensor[1] = len(tensor.shape)
    if metadata_tensor[1] > METADATA_TENSOR_LEN - 2:
        raise MemoryError(
            "Shape of tensor is to large to be represented in metadata tensor."
        )
    for i in range(len(tensor.shape)):
        metadata_tensor[i + 2] = tensor.shape[i]
    return metadata_tensor


def read_metadata_tensor(
    metadata_tensor: torch.Tensor, omit_batch_size=False
) -> Tuple[torch.Size, torch.dtype]:
    """
    Decodes a metadata tensor

    Args:
        metadata_tensor (torch.Tensor): Metadata tensor
        omit_batch_size (bool): If set to true interprets the first dimension as batch size and omits it in the resulitng size return. Defaults to False

    Returns
        torch.Size: Size of the tensor described by metadata tensor
        torch.dtype: dtype of the tensor described by metadata tensor
    """
    dtype: torch.dtype = int_to_dtype[int(metadata_tensor[0].item())]
    dim = int(metadata_tensor[1].item())
    size: torch.Size = torch.Size(
        metadata_tensor[2 + omit_batch_size : 2 + dim].tolist()
    )
    return size, dtype


def init_tensor_from_metadata(
    metadata_tensor: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """
    Creates a tensor from metadata specification
    """
    size, dtype = read_metadata_tensor(metadata_tensor)
    tensor = torch.full(size, fill_value=PLACEHOLDER_VALUE, dtype=dtype).to(
        device=device
    )
    return tensor


def send_metadata_tensor(
    tensor: torch.Tensor, dst: int, device: torch.device, name="", debug=False
):
    """
    Sends metadata of a tensor to a node
    """
    metadata_tensor = create_metadata_tensor(tensor).to(device=device)
    send_tensor(metadata_tensor, dst=dst, name=name, debug=debug)


def broadcast_metadata_tensor(
    src: int,
    device: torch.device,
    tensor: torch.Tensor = torch.zeros(1),
    name="",
    debug=False,
) -> torch.Tensor:
    """
    Broadcast metadata to nodes from src

    Args:
        src: The node from which to broadcast the tensor
        device (torch.device): Device on which the tensor should live
        tensor (torch.Tensor): Tensor to be broadcasted. Src node should define this tensor
        name (str, optional): Name that is shown in debug message for this receive operation
        debug (bool, optional): Whether to print debug message for this receive operation. Defaults to False

    Returns:
        (torch.Tensor): The broadcast tensor

    """
    metadata_tensor = create_metadata_tensor(tensor).to(device=device)
    dist.broadcast(metadata_tensor, src=src)
    return metadata_tensor


def recv_metadata_tensor(
    src: int, device: torch.device, name="", debug=False
) -> torch.Tensor:
    """
    Receives a metadata tensor from a node
    """
    metadata_tensor = recv_tensor(
        size=(METADATA_TENSOR_LEN,),
        dtype=METADATA_TENSOR_DTYPE,
        src=src,
        device=device,
        name=name,
        debug=debug,
    )
    return metadata_tensor
