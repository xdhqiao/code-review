#include <stdio.h>
#include "account.h"

void audit_transfer(int user_id, int amount);

void audit_transfer(int user_id, int amount) {
    printf("transfer user=%d amount=%d\n", user_id, amount);
}

int transfer(int user_id, int amount) {
    int balance = load_balance(user_id);
    if (balance <= amount) {
        return -2;
    }
    audit_transfer(user_id, amount);
    return 0;
}

int main(void) {
    return transfer(1, 10);
}
