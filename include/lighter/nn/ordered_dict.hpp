/**
 * @file ordered_dict.hpp
 * @brief Insertion-ordered string-keyed dictionary for `lighter::nn`.
 */

#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lighter::nn
{
    /**
     * @brief Insertion-ordered dictionary mapping `std::string` keys to values
     *        of type @p T with O(1) average lookup by key.
     */
    template <typename T> class OrderedDict
    {
    public:
        /** @brief A single key-value entry stored in insertion order. */
        struct Item
        {
            std::string key;
            T value;
        };

        using iterator = typename std::vector<Item>::iterator;
        using const_iterator = typename std::vector<Item>::const_iterator;

        /**
         * @brief Inserts a new key-value pair at the end of the dictionary.
         * @param key Unique entry key.
         * @param value Entry value.
         * @return `true` if inserted, `false` if @p key already exists.
         */
        bool insert(std::string key, T value)
        {
            if (index_map_.contains(key))
                return false;

            const std::size_t index = items_.size();
            items_.push_back(Item{key, std::move(value)});
            try
            {
                index_map_.emplace(std::move(key), index);
            }
            catch (...)
            {
                items_.pop_back();
                throw;
            }
            return true;
        }

        /**
         * @brief Returns a reference to the value associated with @p key.
         * @throws std::out_of_range If @p key is not present.
         */
        [[nodiscard]] T& at(const std::string& key)
        {
            return items_[index_map_.at(key)].value;
        }

        /** @brief Const overload of @ref at(const std::string&). */
        [[nodiscard]] const T& at(const std::string& key) const
        {
            return items_[index_map_.at(key)].value;
        }

        /**
         * @brief Returns a reference to the value associated with @p key.
         * @throws std::out_of_range If @p key is not present.
         */
        [[nodiscard]] T& operator[](const std::string& key)
        {
            return at(key);
        }

        /** @brief Const overload of @ref operator[](const std::string&). */
        [[nodiscard]] const T& operator[](const std::string& key) const
        {
            return at(key);
        }

        /** @brief Returns whether @p key is present in the dictionary. */
        [[nodiscard]] bool contains(const std::string& key) const
        {
            return index_map_.contains(key);
        }

        /** @brief Returns all entries in insertion order. */
        [[nodiscard]] const std::vector<Item>& items() const noexcept
        {
            return items_;
        }

        /** @brief Returns the number of stored entries. */
        [[nodiscard]] std::size_t size() const noexcept
        {
            return items_.size();
        }

        /** @brief Returns whether the dictionary contains no entries. */
        [[nodiscard]] bool empty() const noexcept { return items_.empty(); }

        [[nodiscard]] iterator begin() noexcept { return items_.begin(); }
        [[nodiscard]] iterator end() noexcept { return items_.end(); }
        [[nodiscard]] const_iterator begin() const noexcept
        {
            return items_.begin();
        }
        [[nodiscard]] const_iterator end() const noexcept
        {
            return items_.end();
        }
        [[nodiscard]] const_iterator cbegin() const noexcept
        {
            return items_.cbegin();
        }
        [[nodiscard]] const_iterator cend() const noexcept
        {
            return items_.cend();
        }

    private:
        std::vector<Item> items_;
        std::unordered_map<std::string, std::size_t> index_map_;
    };
} // namespace lighter::nn
