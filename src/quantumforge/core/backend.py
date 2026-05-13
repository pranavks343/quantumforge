"""Backend abstraction. Algorithms depend on this interface, not Qiskit classes directly."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from qiskit.transpiler import PassManager


@dataclass
class BackendInfo:
    name: str
    num_qubits: int
    is_simulator: bool


class Backend(ABC):
    
   
    _registry: dict[str, "Backend"] = {}

    @classmethod
    def register(cls, name: str, backend: "Backend") -> None:
        cls._registry[name] = backend

    @classmethod
    def get(cls, name: str) -> "Backend":
        if name in cls._registry:
            return cls._registry[name]
        if name == "statevector":
            backend = StatevectorBackend()
            cls.register(name, backend)
            return backend
        if name.startswith("ibm_"):
            backend = RuntimeBackend(name)
            cls.register(name, backend)
            return backend
        raise KeyError(f"Unknown backend: {name!r}")

    @classmethod
    def reset_registry(cls) -> None:
        """Clear the registry. Use in tests for isolation."""
        cls._registry.clear()

    @property
    @abstractmethod
    def info(self) -> BackendInfo: ...

    @abstractmethod
    def pass_manager(self, optimization_level: int = 3) -> PassManager: ...


class StatevectorBackend(Backend):
    @property
    def info(self) -> BackendInfo:
        return BackendInfo(name="statevector", num_qubits=30, is_simulator=True)

    def pass_manager(self, _optimization_level: int = 3) -> PassManager:
        
        return PassManager([])


class RuntimeBackend(Backend):

    

    
    def __init__(self, backend_name: str):
       
        from qiskit_ibm_runtime import QiskitRuntimeService
        self._service = QiskitRuntimeService()
        self._backend = self._service.backend(backend_name)
        self._name = backend_name


    @property
    def qiskit_backend(self):
        return self._backend
    
    
    @property
    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self._name,
            num_qubits=self._backend.num_qubits,
            is_simulator=False,
        )

    def pass_manager(self, optimization_level: int = 3) -> PassManager:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        return generate_preset_pass_manager(
            backend=self._backend,
            optimization_level=optimization_level,
        )