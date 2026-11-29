"""Execute the two-level norm reducer over six full localhost TCP payloads."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import socket
import sys
import time

import torch


def elapsed(start):
    return (time.perf_counter_ns()-start)/1e9


def payload(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def reduce_loopback(values):
    if sys.byteorder!="little" or set(values)!={0,1,2,3}:
        raise ValueError("Expected four client weights on a little-endian host")
    exemplar=values[0]
    if (exemplar.device.type!="cpu" or exemplar.ndim!=1
        or any(x.device.type!="cpu" or x.dtype!=exemplar.dtype or x.shape!=exemplar.shape for x in values.values())):
        raise ValueError("Returned client norm tensors must use one CPU shape and dtype")
    size=exemplar.numel()*exemplar.element_size()
    listeners={}
    begin=time.perf_counter_ns()
    labels=[f"client{i}_to_edge{i//2}" for i in range(4)]+[f"edge{e}_to_cloud" for e in range(2)]
    try:
        for key in labels:
            listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
            listeners[key]=listener
            listener.settimeout(15)
            listener.bind(("127.0.0.1",0))
            listener.listen(1)
        address={key:listener.getsockname() for key,listener in listeners.items()}
        setup=elapsed(begin)

        def send(key,data):
            entry=elapsed(begin)
            t=time.perf_counter_ns()
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sender:
                sender.settimeout(15); sender.connect(address[key])
                connect=elapsed(t)
                t=time.perf_counter_ns()
                sender.sendall(data); sender.shutdown(socket.SHUT_WR)
                send_duration=elapsed(t)
            return {"link":key,"start":entry,"finish":elapsed(begin),"payload_bytes":len(data),
                    "connect_s":connect,"sendall_shutdown_s":send_duration,
                    "payload_sha256":hashlib.sha256(data).hexdigest()}

        def receive(key):
            entry=elapsed(begin)
            t=time.perf_counter_ns()
            stream,_=listeners[key].accept()
            wait_accept=elapsed(t)
            data=bytearray()
            with stream:
                stream.settimeout(15)
                t=time.perf_counter_ns()
                while len(data)<size:
                    part=stream.recv(size-len(data))
                    if not part:
                        raise ValueError("Incomplete TCP payload")
                    data.extend(part)
                if stream.recv(1):
                    raise ValueError("Unexpected trailing bytes")
                read_duration=elapsed(t)
            tensor=torch.frombuffer(data,dtype=exemplar.dtype).clone()
            return tensor,{"link":key,"start":entry,"finish":elapsed(begin),"payload_bytes":len(data),
                           "accept_wait_s":wait_accept,"recv_eof_s":read_duration,
                           "payload_sha256":hashlib.sha256(data).hexdigest()}

        def edge(e):
            loaded=[receive(f"client{i}_to_edge{e}") for i in (2*e,2*e+1)]
            t=time.perf_counter_ns()
            local=torch.stack([a.float() for a,_ in loaded]).mean(0).to(exemplar.dtype)
            compute=elapsed(t)
            sent=send(f"edge{e}_to_cloud",payload(local))
            return local,[s for _,s in loaded],sent,compute

        def cloud():
            loaded=[receive(f"edge{e}_to_cloud") for e in range(2)]
            t=time.perf_counter_ns()
            final=(loaded[0][0].float()*.5+loaded[1][0].float()*.5).to(exemplar.dtype)
            return final,[r for _,r in loaded],elapsed(t),elapsed(begin)

        with ThreadPoolExecutor(max_workers=7) as pool:
            cloud_job=pool.submit(cloud)
            edges=[pool.submit(edge,e) for e in range(2)]
            clients=[pool.submit(send, f"client{i}_to_edge{i//2}",payload(values[i])) for i in range(4)]
            t=time.perf_counter_ns()
            output,cloud_receives,cloud_reduce_s,available_at=cloud_job.result()
            host_wait_for_cloud=elapsed(t)
            result=[job.result() for job in edges]
            send_log=[job.result() for job in clients]+[r[2] for r in result]
            receive_log=[s for _,rec,_,_ in result for s in rec]+cloud_receives
    finally:
        for listener in listeners.values():
            listener.close()
    finished=elapsed(begin)
    for key in labels:
        a=next(s for s in send_log if s["link"]==key)
        b=next(r for r in receive_log if r["link"]==key)
        if a["payload_sha256"]!=b["payload_sha256"] or a["payload_bytes"]!=size or b["payload_bytes"]!=size:
            raise ValueError("Byte transmission mismatch at "+key)
    # Independent ordinary two-level reference, with the same intermediate dtype.
    expected_edges=[torch.stack([values[i].float() for i in (2*e,2*e+1)]).mean(0).to(exemplar.dtype) for e in (0,1)]
    expected=(.5*expected_edges[0].float()+.5*expected_edges[1].float()).to(exemplar.dtype)
    computed_edges=[r[0] for r in result]
    if payload(expected)!=payload(output) or any(payload(a)!=payload(b) for a,b in zip(expected_edges,computed_edges)):
        raise ValueError("Network reducer differs bitwise from the reference")
    report={"topology":"four clients, two regions and one cloud reducer, seven threads, single host TCP IPv4 loopback",
            "transport":"six dedicated ephemeral listeners; connection identities are implicit in their ports. No application headers.",
            "payload_bytes_each_message":size,"payload_bytes_total_sent":sum(r["payload_bytes"] for r in send_log),
            "payload_bytes_total_received":sum(r["payload_bytes"] for r in receive_log),
            "wan_seconds":None,"tcp_ip_wire_overhead_bytes":None,"sockets_setup_s":setup,
            "result_available_since_phase_start_s":available_at,"host_join_wait_for_cloud_s":host_wait_for_cloud,
            "full_phase_with_setup_and_join_s":finished,"sends":send_log,"receives":receive_log,
            "edge_reduction_cpu_s":[r[3] for r in result],"cloud_reduction_cpu_s":cloud_reduce_s,
            "bitwise_equal_cloud_and_edges":True,"final_payload_sha256":hashlib.sha256(payload(output)).hexdigest(),
            "timing_note":"Nested and concurrent socket/thread spans overlap; use the full phase exactly once. No latency is imputed to the training prefix."}
    return computed_edges,output,report


if __name__=="__main__":
    x={i:(torch.arange(1024)*.001+i*.1).to(torch.bfloat16) for i in range(4)}
    _,_,report=reduce_loopback(x)
    assert report["payload_bytes_total_sent"]==report["payload_bytes_total_received"]==6*2048
    print(json.dumps({"test":"CPU synthetic BF16 1024-element smoke; actual next-step weights are transmitted by continuation.py","result":report},indent=2))
