import socket
import threading
import pickle


class ParameterServer:
    def __init__(self, host="0.0.0.0", port=30000, num_workers=2):
        self.host = host
        self.port = port
        self.num_workers = num_workers

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((host, port))
        self.server.listen(num_workers)

        self.worker_data = {}
        self.lock = threading.Lock()
       

        print(f"PS Server listening on {host}:{port}")

    def handle_worker(self, conn, addr):
        print(f"Worker connected: {addr}")

        while True:
            try:
                data = b""

                while True:
                    packet = conn.recv(4096)

                    if not packet:
                        return

                    data += packet

                    if len(packet) < 4096:
                        break

                grads = pickle.loads(data)

                with self.lock:

                    self.worker_data[addr] = grads

                    # Wait until all workers send gradients
                    while len(self.worker_data) < self.num_workers:
                        pass

                    all_grads = list(self.worker_data.values())

                    avg = []

                    for tensors in zip(*all_grads):
                        avg_tensor = sum(tensors) / len(tensors)
                        avg.append(avg_tensor)

                    # reset for next iteration
                    self.worker_data = {}

                conn.sendall(pickle.dumps(avg))

            except Exception as e:
                print("Worker disconnected:", e)
                break

        conn.close()

    def run(self):
        while True:
            conn, addr = self.server.accept()
            thread = threading.Thread(
                target=self.handle_worker,
                args=(conn, addr)
            )
            thread.start()


if __name__ == "__main__":
    ps = ParameterServer(host="0.0.0.0", port=30000, num_workers=2)
    ps.run()