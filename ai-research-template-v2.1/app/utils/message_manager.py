
"""
Inti Mekanisme
messages adalah field state LangGraph yang memakai custom reducer 
manage_messages, bukan operator.add biasa. Reducer ini didefinisikan 
di ai-research-template-v2.1/app/utils/message_manager.py:48 dan dipasang 
ke state di ai-research-template-v2.1 schemas - ChatbotSchema.py:139.
"""

"""
Message Manager — Custom Annotated State Reducer

Menggantikan `operator.add` untuk messages di RAGState.
Mendukung operasi: append, replace, combine, remove.

Nodes bisa return:
1. Plain list → append otomatis (backward compatible)
2. MessageOp  → operasi khusus (replace/combine/remove)
3. Campuran   → list berisi MessageOp + plain messages

Usage di node return:
    # Append (default, backward compatible)
    return {"messages": [HumanMessage(content="hi"), AIMessage(content="hello")]}

    # Remove messages at specific indices
    return {"messages": [MessageOp(op="remove", indices=[0, 1, 2])]}

    # Replace message at index 3
    return {"messages": [MessageOp(op="replace", index=3, message=AIMessage(content="new"))]}

    # Combine messages at indices 1-5 into one summary message
    return {"messages": [MessageOp(op="combine", indices=[1,2,3,4,5], message=AIMessage(content="summary"))]}
"""





from dataclasses import dataclass, field
from typing import Any, List, Optional, Literal


@dataclass
class MessageOp:
    """Wrapper untuk operasi message non-append.
    
    Attributes:
        op: Tipe operasi — "append", "replace", "combine", "remove"
        message: Pesan tunggal untuk replace/combine (hasil penggabungan)
        messages: List pesan untuk append massal
        index: Index target untuk replace (single)
        indices: List index target untuk remove/combine
    """
    op: Literal["append", "replace", "combine", "remove"]
    message: Optional[Any] = None           # single message (replace/combine result)
    messages: Optional[List[Any]] = None    # list of messages (append)
    index: Optional[int] = None             # target index (replace)
    indices: Optional[List[int]] = None     # target indices (remove/combine)


def manage_messages(left: list, right) -> list:
    """Custom untuk RAGState.messages.
    """


    if right is None:
        return left

    result = list(left) if left else []

    # Jika right bukan list, bungkus
    if not isinstance(right, list):
        right = [right]

    # Pisahkan operasi khusus dan plain messages
    ops = [u for u in right if isinstance(u, MessageOp)]
    plain = [u for u in right if not isinstance(u, MessageOp)]

    # Proses operasi khusus terlebih dahulu (urutan: remove → combine → replace)
    # Urutkan agar operasi yang mengubah index diproses dengan benar
    for op in ops:
        result = _apply_op(result, op)

    # Append plain messages di akhir
    result.extend(plain)

    return result


def _apply_op(messages: list, op: MessageOp) -> list:
    """Apply satu MessageOp ke list messages.
    
    Args:
        messages: List messages saat ini
        op: Operasi yang akan dijalankan
    
    Returns:
        List messages setelah operasi
    """
    if op.op == "append":
        # Tambah messages ke akhir list
        if op.messages:
            messages.extend(op.messages)
        elif op.message:
            messages.append(op.message)

    # elif op.op == "replace":
    #     # Ganti message di index tertentu
    #     if op.index is not None and op.message is not None:
    #         if 0 <= op.index < len(messages):
    #             messages[op.index] = op.message

    elif op.op == "remove":
        # Hapus messages di indices tertentu
        if op.indices:
            remove_set = set(op.indices)
            messages = [m for i, m in enumerate(messages) if i not in remove_set]

    # elif op.op == "combine":
    #     # Hapus messages di indices, sisipkan message gabungan di posisi pertama
    #     # yang dihapus. Cocok untuk summarization.
    #     if op.indices and op.message is not None:
    #         min_idx = min(op.indices)
    #         remove_set = set(op.indices)
    #         messages = [m for i, m in enumerate(messages) if i not in remove_set]
    #         # Sisipkan summary message di posisi awal (atau posisi min_idx yang sudah bergeser)
    #         insert_pos = min(min_idx, len(messages))
    #         messages.insert(insert_pos, op.message)

    return messages
