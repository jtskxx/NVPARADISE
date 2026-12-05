/* Test body appended to upstream's GPL-2.0-only mocked PCI fixture. */
int main(void)
{
    /* The Ada module never takes over an Ampere target. */
    reset("0000:01:00.0");
    add("0000:01:00.0", RTX_3090, false);
    run();
    assert(!fake.loads && !fake.started && logged("no supported card"));

    /* Explicit 4090 target leaves other cards untouched. */
    reset("0000:01:00.0");
    add("0000:01:00.0", RTX_4090, false);
    add("0000:02:00.0", RTX_4090, false);
    fake.expected_concurrent = 1;
    run();
    assert(fake.unlocks[0] && !fake.unlocks[1] && fake.loads == 1);
    assert(logged("nvparadise_ada_unlock: unlocked"));

    /* Experimental AD103 needs both the flag and an exact target in the list. */
    reset("0000:01:00.0");
    add("0000:01:00.0", RTX_4070TI_SUPER, false);
    run();
    assert(!fake.loads && !fake.started);
    reset("all");
    ad103_experimental = true;
    add("0000:01:00.0", RTX_4070TI_SUPER, false);
    run();
    assert(!fake.loads && !fake.started);
    reset("0000:01:00.0,0000:02:00.0");
    ad103_experimental = true;
    add("0000:01:00.0", RTX_4070TI_SUPER, false);
    add("0000:02:00.0", RTX_4090, false);
    fake.expected_concurrent = 2;
    run();
    assert(fake.unlocks[0] && fake.unlocks[1]);
    reset("0000:01:00.0");
    ad103_experimental = true;
    add("0000:01:00.0", RTX_4070TI_SUPER, false);
    fake.expected_concurrent = 1;
    run();
    assert(fake.loads == 1 && fake.unlocks[0]);

    /* Neighboring Ada IDs and Blackwell remain excluded, even with opt-in. */
    unsigned short excluded[] = {0x2757, 0x28a0, 0x28e0, 0x28e1, 0x2b85};
    for (unsigned int i = 0; i < sizeof(excluded) / sizeof(excluded[0]); i++) {
        reset("0000:01:00.0");
        ad103_experimental = true;
        add("0000:01:00.0", excluded[i], false);
        run();
        assert(!fake.loads && !fake.started);
    }

    /* Every admitted experimental identity needs its own flag; named cards
     * can coexist with another selected GPU without widening admission. */
    for (unsigned i = 0; i < ARRAY_SIZE(experimental_ids); ++i) {
        const struct experimental_id *id = &experimental_ids[i];
        reset("0000:01:00.0");
        add("0000:01:00.0", id->device, false);
        run(); assert(!fake.started);
        reset("0000:01:00.0,0000:02:00.0");
        *(bool *)id->enabled = true;
        add("0000:01:00.0", id->device, false);
        add("0000:02:00.0", RTX_4090, false);
        fake.expected_concurrent = 2;
        run(); assert(fake.unlocks[0] && fake.unlocks[1]);
        reset("all");
        *(bool *)id->enabled = true;
        add("0000:01:00.0", id->device, false);
        fake.expected_concurrent = !id->exact;
        run(); assert(fake.started == !id->exact);
    }

    /* A bound GPU cannot be modified; absence of targets is inert. */
    reset("0000:01:00.0");
    add("0000:01:00.0", RTX_4090, true);
    run();
    assert(!fake.unlocks[0] && logged("unlock failed"));
    reset(NULL);
    add("0000:01:00.0", RTX_4090, false);
    run();
    assert(!fake.loads && !fake.started && !fake.releases);
    return 0;
}
