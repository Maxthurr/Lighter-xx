#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/data/dataloader.hpp>
#include <lighter/data/mnist.hpp>
#include <lighter/nn/activations.hpp>
#include <lighter/nn/linear.hpp>
#include <lighter/nn/losses.hpp>
#include <lighter/nn/module.hpp>
#include <lighter/nn/optimizers.hpp>
#include <lighter/nn/sequential.hpp>
#include <lighter/operations/random.hpp>
#include <lighter/operations/reductions.hpp>
#include <memory>
#include <string>
#include <utility>

using namespace lighter;

namespace
{
    constexpr std::size_t SEED = 42;
    constexpr std::size_t EPOCHS = 5;
    constexpr std::size_t BATCH_SIZE = 64;
    constexpr double LR = 1e-3;
    constexpr std::size_t HIDDEN_SIZE = 128;
    constexpr std::size_t HIDDEN_LAYERS = 2;
    constexpr const char* DATA_DIR = "./data/mnist/";

    // Same MLP class as in the Pytorch file
    class MLP : public nn::Module
    {
    public:
        MLP(std::size_t input_size, std::size_t hidden_size,
            std::size_t output_size, std::size_t hidden_layers)
            : Module()
            , net_(register_module("net", std::make_shared<nn::Sequential>()))
        {
            net_->push_back(nn::Linear(input_size, hidden_size));
            net_->push_back(nn::ReLU());

            for (std::size_t i = 1; i < hidden_layers; ++i)
            {
                net_->push_back(nn::Linear(hidden_size, hidden_size));
                net_->push_back(nn::ReLU());
            }

            net_->push_back(nn::Linear(hidden_size, output_size));
        }

        Tensor forward(const Tensor& x) const { return net_->forward(x); }

    private:
        std::shared_ptr<nn::Sequential> net_;
    };

    template <typename Model, typename Criterion>
    double train_one_epoch(Model& model, data::DataLoader& loader,
                           Criterion& criterion, nn::Optimizer& optimizer)
    {
        model.train();
        double total_loss = 0.0;
        std::size_t total_samples = 0;

        for (auto [inputs, targets] : loader)
        {
            optimizer.zero_grad();
            auto logits = model(inputs);
            Tensor loss = criterion(logits, targets);
            loss.backward();
            optimizer.step();

            const std::size_t batch_size = inputs.shape()[0];
            total_loss += static_cast<double>(loss.item<float>()) *
                          static_cast<double>(batch_size);
            total_samples += batch_size;
        }

        return total_loss / static_cast<double>(total_samples);
    }

    template <typename Model, typename Criterion>
    std::pair<double, double> evaluate(Model& model, data::DataLoader& loader,
                                       Criterion& criterion)
    {
        model.eval();
        double total_loss = 0.0;
        std::size_t total_samples = 0;
        std::size_t correct = 0;

        {
            NoGrad guard;
            for (auto [inputs, targets] : loader)
            {
                const Tensor logits = model(inputs);
                Tensor loss = criterion(logits, targets);

                const std::size_t batch_size = inputs.shape()[0];
                total_loss += static_cast<double>(loss.item<float>()) *
                              static_cast<double>(batch_size);

                // This will be changed to argmax and Tensor comparisons when
                // they are supported
                const auto pred_idx =
                    logits.max(1).indices.to_vector<std::int64_t>();
                const auto target_idx =
                    targets.max(1).indices.to_vector<std::int64_t>();
                for (std::size_t i = 0; i < pred_idx.size(); ++i)
                    if (pred_idx[i] == target_idx[i])
                        ++correct;

                total_samples += batch_size;
            }
        }

        return {total_loss / static_cast<double>(total_samples),
                static_cast<double>(correct) /
                    static_cast<double>(total_samples)};
    }
} // namespace

int main()
{
    Device device = cuda::is_available() ? Device::CUDA : Device::CPU;
    std::cout << "Using device: " << (device == Device::CUDA ? "cuda" : "cpu")
              << '\n';
    lighter::manual_seed(SEED);

    data::MNISTDataset mnist_train(DATA_DIR, true);
    data::MNISTDataset mnist_test(DATA_DIR, false);

    auto trainloader =
        data::DataLoader(mnist_train, BATCH_SIZE, true, false, device);
    auto testloader =
        data::DataLoader(mnist_test, BATCH_SIZE, false, false, device);

    auto model = MLP(28 * 28, HIDDEN_SIZE, 10, HIDDEN_LAYERS);
    model.to(device);

    auto criterion = nn::CrossEntropyLoss();
    auto optimizer = nn::AdamW(model.parameters(), LR);

    const auto total_start = std::chrono::steady_clock::now();

    for (std::size_t epoch = 1; epoch <= EPOCHS; ++epoch)
    {
        const auto epoch_start = std::chrono::steady_clock::now();

        const double train_loss =
            train_one_epoch(model, trainloader, criterion, optimizer);
        const auto [val_loss, val_acc] = evaluate(model, testloader, criterion);

        const double epoch_time =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          epoch_start)
                .count();

        std::cout << std::fixed << std::setprecision(4) << "Epoch " << epoch
                  << '/' << EPOCHS << " | train_loss=" << train_loss
                  << " | val_loss=" << val_loss
                  << " | val_acc=" << std::setprecision(2) << (val_acc * 100.0)
                  << "% | time=" << epoch_time << "s\n";
    }

    const double total_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      total_start)
            .count();
    std::cout << std::fixed << std::setprecision(2)
              << "Total training time: " << total_time << "s\n";
}
