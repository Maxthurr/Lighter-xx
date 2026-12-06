#include "autograd/grad_mode.hpp"

#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>

TEST(NoGradTest, DisablesGradientTrackingWithinScope)
{
    EXPECT_TRUE(lighter::autograd::detail::get_grad_enabled());

    {
        const lighter::NoGrad guard;
        EXPECT_FALSE(lighter::autograd::detail::get_grad_enabled());
    }

    EXPECT_TRUE(lighter::autograd::detail::get_grad_enabled());
}

TEST(NoGradTest, NestedScopesRestorePreviousState)
{
    const lighter::NoGrad outer_guard;
    EXPECT_FALSE(lighter::autograd::detail::get_grad_enabled());

    {
        const lighter::NoGrad inner_guard;
        EXPECT_FALSE(lighter::autograd::detail::get_grad_enabled());
    }

    EXPECT_FALSE(lighter::autograd::detail::get_grad_enabled());
}
