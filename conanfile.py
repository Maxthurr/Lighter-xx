from conan import ConanFile


class LighterConan(ConanFile):
    name = "lighter"
    version = "0.1.0"

    settings = "os", "compiler", "build_type", "arch"

    options = {
        "with_tests": [True, False],
    }

    default_options = {
        "with_tests": False,
    }

    generators = "CMakeDeps", "CMakeToolchain"

    def requirements(self):
        self.requires("onetbb/2023.1.0")

        if self.options.with_tests:
            self.requires("gtest/1.18.0")
