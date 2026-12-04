from std.ffi import external_call
from std.os import abort


def remote_element_type(kind: String) -> Bool:
    return kind in ["actuator", "corotActuator", "adapter", "genericClient"]


def remote_response_name(kind: String, name: String) -> String:
    if not remote_element_type(kind):
        return ""
    if name in ["localForce", "localForces"]:
        return "localForce"
    if name in ["basicForce", "basicForces", "daqForce", "daqForces"]:
        return "basicForce"
    if name in [
        "defo",
        "deformation",
        "deformations",
        "basicDefo",
        "basicDeformation",
        "basicDeformations",
        "ctrlDisp",
        "ctrlDisplacement",
        "ctrlDisplacements",
    ]:
        return "ctrlDisp"
    if kind != "genericClient" and name in ["daqDisp", "daqDisplacement", "daqDisplacements"]:
        return "daqDisp"
    if kind in ["adapter", "genericClient"]:
        if name in ["ctrlVel", "ctrlVelocity", "ctrlVelocities"] or (
            kind == "adapter" and name in ["basicVel", "basicVelocity", "basicVelocities"]
        ):
            return "ctrlVel"
        if name in ["ctrlAccel", "ctrlAcceleration", "ctrlAccelerations"] or (
            kind == "adapter" and name in ["basicAccel", "basicAcceleration", "basicAccelerations"]
        ):
            return "ctrlAccel"
    return ""


@fieldwise_init
struct AdapterProperties(Copyable, Movable):
    var port: Int
    var udp: Bool
    var directions: List[Int]
    var stiffness: List[Float64]
    var mass: List[Float64]
    var client_address: String
    var data_size: Int


struct ChannelSocket(Movable):
    var fd: Int32
    var udp: Bool

    def __init__(out self, udp: Bool):
        self.fd = -1
        self.udp = udp

    def open(mut self):
        self.fd = external_call["socket", Int32](Int32(2), Int32(2 if self.udp else 1), Int32(0))
        if self.fd < 0:
            abort("remote test socket creation failed")

    def __deinit__(deinit self):
        if self.fd >= 0:
            _ = external_call["close", Int32](self.fd)

    def transfer[send: Bool](self, data: Pointer[UInt8, _], size: Int):
        var offset = 0
        while offset < size:
            # The UDP Channel splits vectors at MAX_UDP_DATAGRAM byte boundaries.
            var count = min(9126, size - offset) if self.udp else size - offset
            var transferred: Int
            comptime if send:
                transferred = external_call["send", Int](
                    self.fd, data.unsafe_offset(offset), count, Int32(0x4000)
                )
            else:
                transferred = external_call["recv", Int](
                    self.fd, data.unsafe_offset(offset), count, Int32(0)
                )
            if transferred <= 0 or (self.udp and transferred != count):
                abort("actuator peer disconnected or sent an incomplete frame")
            offset += transferred


struct RemoteTestServer(Movable):
    """OpenSees remote-testing server, using the native-endian channel protocol."""

    var port: Int
    var socket: ChannelSocket
    var last_time: Float64
    var width: Int
    var force_offset: Int
    var data: List[Float64]
    var control: List[Float64]
    var control_velocity: List[Float64]
    var control_acceleration: List[Float64]

    def __init__(out self, port: Int, udp: Bool, width: Int):
        self.port = port
        self.socket = ChannelSocket(udp)
        self.last_time = 0.0
        self.width = width
        self.force_offset = width
        self.data = []
        self.control = List[Float64](length=width, fill=0.0)
        self.control_velocity = []
        self.control_acceleration = []

    def connect(mut self):
        self.socket.open()
        var address = SIMD[DType.uint16, 8](0)
        address[0] = 2
        address[1] = external_call["htons", UInt16](UInt16(self.port))
        var reuse = Int32(1)
        _ = external_call["setsockopt", Int32](
            self.socket.fd, Int32(1), Int32(2), Pointer(to=reuse), UInt32(4)
        )
        if external_call["bind", Int32](self.socket.fd, Pointer(to=address), UInt32(16)) < 0:
            abort("cannot bind actuator port")
        if self.socket.udp:
            var peer_size = UInt32(16)
            var handshake = UInt8(0)
            if (
                external_call["recvfrom", Int](
                    self.socket.fd,
                    Pointer(to=handshake),
                    Int(1),
                    Int32(0),
                    Pointer(to=address),
                    Pointer(to=peer_size),
                )
                != 1
            ):
                abort("actuator UDP peer handshake failed")
            if external_call["connect", Int32](self.socket.fd, Pointer(to=address), peer_size) < 0:
                abort("cannot select actuator UDP peer")
            handshake = 98
            self.socket.transfer[True](Pointer(to=handshake), 1)
        else:
            if external_call["listen", Int32](self.socket.fd, Int32(1)) < 0:
                abort("cannot listen on actuator port")
            var peer = external_call["accept", Int32](self.socket.fd, Int(0), Int(0))
            if peer < 0:
                abort("cannot accept actuator peer")
            _ = external_call["close", Int32](self.socket.fd)
            self.socket.fd = peer
        var sizes = List[Int32](length=11, fill=Int32(0))
        self.socket.transfer[False](sizes.unsafe_ptr().unsafe_bitcast[UInt8](), 44)

        var control_size = 1
        var daq_size = 0
        for i in range(5):
            if sizes[i] not in [Int32(0), Int32(self.width)] or sizes[i + 5] not in [
                Int32(0),
                Int32(self.width),
            ]:
                abort("remote test channel handshake has incompatible dimensions")
            control_size += Int(sizes[i])
            daq_size += Int(sizes[i + 5])
        if (
            Int(sizes[0]) != self.width
            or Int(sizes[5]) != self.width
            or Int(sizes[8]) != self.width
            or Int(sizes[10]) < max(control_size, daq_size)
        ):
            abort(
                "remote test channel requires control displacement and DAQ displacement and force"
            )
        self.control_velocity.resize(Int(sizes[1]), 0.0)
        self.control_acceleration.resize(Int(sizes[2]), 0.0)
        self.force_offset = Int(sizes[5]) + Int(sizes[6]) + Int(sizes[7])
        # Bound memory acquired from an untrusted handshake before allocating its frame.
        if sizes[10] > 2097152:
            abort("remote test frame exceeds 16 MiB")
        self.data.resize(Int(sizes[10]), 0.0)

    def advance(mut self, time: Float64, displacement: List[Float64], force: List[Float64]):
        if self.socket.fd < 0:
            self.connect()
        if time <= self.last_time:
            return
        var size = len(self.data) * 8
        self.socket.transfer[False](self.data.unsafe_ptr().unsafe_bitcast[UInt8](), size)
        if self.data[0] == 10.0:
            for i in range(len(self.data)):
                self.data[i] = 0.0
            for i in range(self.width):
                self.data[i] = displacement[i]
                self.data[self.force_offset + i] = -force[i]
            self.socket.transfer[True](self.data.unsafe_ptr().unsafe_bitcast[UInt8](), size)
            self.socket.transfer[False](self.data.unsafe_ptr().unsafe_bitcast[UInt8](), size)
        if self.data[0] != 3.0:
            abort("remote test peer must send a setTrialResponse frame")
        for i in range(self.width):
            self.control[i] = self.data[1 + i]
        for i in range(len(self.control_velocity)):
            self.control_velocity[i] = self.data[1 + self.width + i]
        for i in range(len(self.control_acceleration)):
            self.control_acceleration[i] = self.data[
                1 + self.width + len(self.control_velocity) + i
            ]
        self.last_time = time


@fieldwise_init
struct ActuatorChannel(Movable):
    var element: Int
    var state_index: Int
    var length: Float64
    var rigidity: Float64
    var server: RemoteTestServer


struct AdapterChannel(Movable):
    var element: Int
    var server: RemoteTestServer
    var displacement: List[Float64]
    var control_dofs: List[Int]
    var force: List[Float64]

    def __init__(out self, element: Int, properties: AdapterProperties):
        var count = len(properties.directions)
        self.element = element
        self.server = RemoteTestServer(properties.port, properties.udp, count)
        self.displacement = List[Float64](length=count, fill=0.0)
        self.control_dofs = List[Int](length=count, fill=-1)
        self.force = List[Float64](length=count, fill=0.0)


struct RemoteElementClient(Movable):
    var element: Int
    var mass_fetched: Bool
    var socket: ChannelSocket
    var send_data: List[Float64]
    var receive_data: List[Float64]
    var initial: List[Float64]
    var force: List[Float64]

    def __init__(out self, element: Int, properties: AdapterProperties):
        self.element = element
        self.mass_fetched = False
        self.socket = ChannelSocket(properties.udp)
        var n = len(properties.directions)
        var size = max(properties.data_size, max(3 * n + 2, n * n))
        self.send_data = List[Float64](length=size, fill=0.0)
        self.receive_data = List[Float64](length=size, fill=0.0)
        self.initial = []
        self.force = List[Float64](length=n, fill=0.0)

    def __deinit__(deinit self):
        if self.socket.fd >= 0:
            self.send_data[0] = 99.0
            # A disconnected peer during cleanup must not prevent domain teardown.
            _ = external_call["send", Int](
                self.socket.fd,
                self.send_data.unsafe_ptr().unsafe_bitcast[UInt8](),
                len(self.send_data) * 8,
                Int32(0x4000),
            )

    def connect(mut self, properties: AdapterProperties):
        self.socket.open()
        var address = SIMD[DType.uint16, 8](0)
        address[0] = 2
        address[1] = external_call["htons", UInt16](UInt16(properties.port))
        var ip = properties.client_address.copy()
        if (
            external_call["inet_pton", Int32](
                Int32(2),
                ip.as_c_string_span().ptr(),
                Pointer(to=address).unsafe_bitcast[UInt8]().unsafe_offset(4),
            )
            != 1
        ):
            abort("genericClient requires an IPv4 server address")
        if external_call["connect", Int32](self.socket.fd, Pointer(to=address), UInt32(16)) < 0:
            abort("genericClient could not connect to the server")
        if self.socket.udp:
            var handshake = UInt8(97)
            self.socket.transfer[True](Pointer(to=handshake), 1)
            self.socket.transfer[False](Pointer(to=handshake), 1)
            if handshake != 98:
                abort("genericClient UDP handshake failed")
        var n = Int32(len(properties.directions))
        var sizes: List[Int32] = [n, n, n, 0, 1, 0, 0, 0, n, 0, Int32(len(self.send_data))]
        self.socket.transfer[True](sizes.unsafe_ptr().unsafe_bitcast[UInt8](), 44)

    def command(mut self, action: Int):
        self.send_data[0] = Float64(action)
        self.socket.transfer[True](
            self.send_data.unsafe_ptr().unsafe_bitcast[UInt8](), len(self.send_data) * 8
        )
        if action >= 6 and action <= 15:
            self.socket.transfer[False](
                self.receive_data.unsafe_ptr().unsafe_bitcast[UInt8](), len(self.receive_data) * 8
            )

    def set_trial(
        mut self,
        properties: AdapterProperties,
        dofs: List[Int],
        time: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
    ):
        if self.socket.fd < 0:
            self.connect(properties)
        var n = len(properties.directions)
        for j in range(n):
            var d = dofs[properties.directions[j]]
            self.send_data[1 + j] = u[d]
            self.send_data[1 + n + j] = v[d] if len(v) else 0.0
            self.send_data[1 + 2 * n + j] = a[d] if len(a) else 0.0
        self.send_data[1 + 3 * n] = time
        self.command(3)

    def request_matrix(
        mut self, action: Int, props: AdapterProperties, dof_count: Int
    ) -> List[Float64]:
        if self.socket.fd < 0:
            self.connect(props)
        self.command(action)
        if action == 15:
            self.mass_fetched = True
        var matrix = List[Float64](length=dof_count * dof_count, fill=0.0)
        var n = len(props.directions)
        for i in range(n):
            for j in range(n):
                matrix[props.directions[i] * dof_count + props.directions[j]] += self.receive_data[
                    j * n + i
                ]
        return matrix^

    def stiffness_and_force(
        mut self,
        props: AdapterProperties,
        dofs: List[Int],
        u: List[Float64],
        mut stiffness: List[Float64],
        mut load: List[Float64],
        initial: Bool,
    ):
        var n = len(props.directions)
        if not initial or len(self.initial) == 0:
            self.command(12 if initial else 13)
            if initial:
                self.initial = self.receive_data.copy()
        for i in range(n):
            for j in range(n):
                # Matrix::operator() uses column-major storage on the wire.
                stiffness[props.directions[i] * len(dofs) + props.directions[j]] = self.initial[
                    j * n + i
                ] if initial else self.receive_data[j * n + i]
        self.command(10)
        for i in range(n):
            var row = props.directions[i]
            self.force[i] = self.receive_data[i]
            var equivalent = -self.force[i]
            for j in range(n):
                equivalent += (
                    stiffness[row * len(dofs) + props.directions[j]] * u[dofs[props.directions[j]]]
                )
            load[row] = equivalent
