// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract FLBudget {
    error Unauthorized();
    error InvalidParameters();
    error AlreadySet();
    error WrongPhase();
    error InvalidReveal();
    error BudgetExceeded();
    error NotAudited();
    error AuditPending();

    event RegulatorAssigned(address indexed regulator);
    event CoordinatorSet(address indexed coordinator);
    event ValidatorAdded(address indexed validator);
    event ClientRegistered(address indexed client, bytes32 vrfPkHash, bytes32 dataRoot);
    event ClientApproved(address indexed client);
    event BudgetSet(uint32 T, uint32 K, uint256 auditProbPpm, uint256 clip, uint256[] caps, uint256[] rdpTable);
    event AuditPolicySet(bytes32 policyHash);
    event RecoveryPolicySet(bool enabled);
    event RandomnessCommitted(uint32 indexed t, bytes32 hBeacon, bytes32 hAudit);
    event RoundStarted(uint32 indexed t, bytes32 hModel, uint256 submitDeadline);
    event BeaconRevealed(uint32 indexed t, bytes32 beacon);
    event NoisySubmitted(uint32 indexed t, address indexed client, bytes32 hNoisy, bytes32 traceRoot, string uri);
    event AggregateSubmitted(uint32 indexed t, bytes32 hAgg, string uri, uint256 challengeDeadline, uint256 quorum, bytes32 hIncluded);
    event AuditRevealed(uint32 indexed t, bytes32 auditSeed);
    event AuditReported(uint32 indexed t, address indexed client, bool pass);
    event AggregateChallenged(uint32 indexed t, address indexed challenger, bytes32 hRecomputed);
    event ChallengeVoted(uint32 indexed t, address indexed validator, bool aggregateInvalid);
    event AggregateInvalidated(uint32 indexed t);

    struct Round {
        uint256 submitDeadline;
        uint256 challengeDeadline;
        bytes32 hBeacon;
        bytes32 hAudit;
        bytes32 hModel;
        bytes32 beacon;
        bytes32 auditSeed;
        bytes32 hAgg;
        bytes32 hRecomputed;
        bytes32 hIncluded;
        string aggregateUri;
        address challenger;
        bool randomnessCommitted;
        bool beaconRevealed;
        bool auditRevealed;
        bool aggregateInvalid;
        uint256 validatorCount;
        uint256 quorum;
        uint256 invalidVotes;
    }

    enum Status { None, Submitted, AuditPassed, Invalid }
    struct Submission {
        Status status;
        bytes32 hNoisy;
        bytes32 traceRoot;
        string uri;
    }

    address public immutable regulator;
    address public coordinator;
    uint256 public nValidators;
    // One-based enrollment index for the validator snapshot.
    mapping(address => uint256) public validatorIndex;
    mapping(address => bytes32) public vrfPkHashes;
    mapping(address => bytes32) public dataRoots;
    mapping(address => bool) public approved;
    mapping(address => bool) public suspended;
    bool public recoveryEnabled;
    mapping(address => uint32) public eligibleAt;
    mapping(address => uint32) public failureCount;
    mapping(address => uint256[]) private rdpSpent;
    uint256 public clip;
    uint32 public T;
    uint256 public auditProbPpm;
    uint32 public K;
    uint256[] public caps;
    uint256[] public rdpTable;
    uint32 public nextRound;
    bytes32 public auditPolicyHash;

    mapping(uint32 => Round) private rounds;
    mapping(uint32 => address[]) private roundParticipants;
    mapping(uint32 => mapping(address => Submission)) public submissions;
    mapping(uint32 => mapping(address => bool)) public voted;

    constructor() {
        regulator = msg.sender;
        emit RegulatorAssigned(msg.sender);
    }

    modifier onlyRegulator() {
        if (msg.sender != regulator) revert Unauthorized();
        _;
    }

    modifier onlyCoordinator() {
        if (msg.sender != coordinator) revert Unauthorized();
        _;
    }

    modifier activeClient() {
        if (!approved[msg.sender] || (suspended[msg.sender] && !recoveryEnabled)) revert Unauthorized();
        _;
    }

    function setCoordinator(address account) external onlyRegulator {
        if (account == address(0)) revert InvalidParameters();
        coordinator = account;
        emit CoordinatorSet(account);
    }

    function addValidator(address account) external onlyRegulator {
        if (account == address(0)) revert InvalidParameters();
        if (validatorIndex[account] != 0) revert AlreadySet();
        validatorIndex[account] = ++nValidators;
        emit ValidatorAdded(account);
    }

    function registerClient(bytes32 vrfPkHash, bytes32 dataRoot) external {
        if (vrfPkHash == bytes32(0)) revert InvalidParameters();
        if (vrfPkHashes[msg.sender] != bytes32(0)) revert AlreadySet();
        vrfPkHashes[msg.sender] = vrfPkHash;
        dataRoots[msg.sender] = dataRoot;
        emit ClientRegistered(msg.sender, vrfPkHash, dataRoot);
    }

    function approveClient(address client) external onlyRegulator {
        if (vrfPkHashes[client] == bytes32(0)) revert InvalidParameters();
        if (approved[client]) revert AlreadySet();
        approved[client] = true;
        emit ClientApproved(client);
    }

    /// @dev Caps and the flattened per-round RDP costs use units of 1e-9.
    function setBudget(
        uint32 totalRounds, uint32 orders, uint256 ppm, uint256 clipping,
        uint256[] calldata orderCaps, uint256[] calldata table
    ) external onlyRegulator {
        if (T != 0) revert AlreadySet();
        if (totalRounds == 0 || orders == 0 || orders > 12 || ppm > 1_000_000 ||
            orderCaps.length != orders || table.length != uint256(totalRounds) * orders) revert InvalidParameters();
        // The full schedule must fit even for orders that do not certify the budget.
        uint256[] memory totals = new uint256[](orders);
        for (uint256 i; i < table.length; ++i) {
            uint256 k = i % orders;
            if (table[i] > type(uint256).max - totals[k]) revert InvalidParameters();
            totals[k] += table[i];
        }
        T = totalRounds;
        K = orders;
        auditProbPpm = ppm;
        clip = clipping;
        caps = orderCaps;
        rdpTable = table;
        emit BudgetSet(totalRounds, orders, ppm, clipping, orderCaps, table);
    }

    /// @dev Freeze public replay configuration before the first training round.
    function setAuditPolicy(bytes32 policyHash) external onlyRegulator {
        if (T == 0 || nextRound != 0) revert WrongPhase();
        if (auditPolicyHash != bytes32(0)) revert AlreadySet();
        if (policyHash == bytes32(0)) revert InvalidParameters();
        auditPolicyHash = policyHash;
        emit AuditPolicySet(policyHash);
    }

    function setRecoveryPolicy(bool enabled) external onlyRegulator {
        if (T == 0 || nextRound != 0 || auditPolicyHash != bytes32(0)) revert WrongPhase();
        recoveryEnabled = enabled;
        emit RecoveryPolicySet(enabled);
    }

    function commitRandomness(uint32 t, bytes32 hBeacon, bytes32 hAudit) external onlyRegulator {
        if (t >= T) revert InvalidParameters();
        Round storage r = rounds[t];
        if (r.randomnessCommitted) revert AlreadySet();
        r.randomnessCommitted = true;
        r.hBeacon = hBeacon;
        r.hAudit = hAudit;
        emit RandomnessCommitted(t, hBeacon, hAudit);
    }

    function startRound(uint32 t, bytes32 hModel, uint64 submitBlocks) external onlyCoordinator {
        Round storage r = rounds[t];
        if (auditPolicyHash == bytes32(0)) revert WrongPhase();
        if (t != nextRound || !r.randomnessCommitted) revert WrongPhase();
        if (submitBlocks == 0) revert InvalidParameters();
        nextRound++;
        r.hModel = hModel;
        r.submitDeadline = block.number + submitBlocks;
        emit RoundStarted(t, hModel, r.submitDeadline);
    }

    function revealBeacon(uint32 t, bytes32 s) external onlyRegulator {
        Round storage r = rounds[t];
        if (r.submitDeadline == 0 || block.number >= r.submitDeadline) revert WrongPhase();
        if (r.beaconRevealed) revert AlreadySet();
        if (keccak256(abi.encodePacked(s)) != r.hBeacon) revert InvalidReveal();
        r.beaconRevealed = true;
        r.beacon = s;
        emit BeaconRevealed(t, s);
    }

    function submitNoisy(uint32 t, bytes32 hNoisy, bytes32 traceRoot, string calldata uri) external activeClient {
        if (suspended[msg.sender] && t < eligibleAt[msg.sender]) revert Unauthorized();
        Round storage r = rounds[t];
        if (!r.beaconRevealed || block.number >= r.submitDeadline) revert WrongPhase();
        Submission storage u = submissions[t][msg.sender];
        if (u.status != Status.None) revert AlreadySet();
        _charge(t, msg.sender);
        u.status = Status.Submitted;
        u.hNoisy = hNoisy;
        u.traceRoot = traceRoot;
        u.uri = uri;
        roundParticipants[t].push(msg.sender);
        emit NoisySubmitted(t, msg.sender, hNoisy, traceRoot, uri);
    }

    function _charge(uint32 t, address client) private {
        uint256 orders = K;
        uint256 offset = uint256(t) * orders;
        uint256[] storage spent = rdpSpent[client];
        bool first = spent.length == 0;
        uint256[] memory next = new uint256[](orders);
        bool fits;
        for (uint256 k; k < orders; ++k) {
            next[k] = (first ? 0 : spent[k]) + rdpTable[offset + k];
            uint256 cap = caps[k];
            if (cap != 0 && next[k] <= cap) fits = true;
        }
        if (!fits) revert BudgetExceeded();
        for (uint256 k; k < orders; ++k) {
            if (first) spent.push(next[k]);
            else spent[k] = next[k];
        }
    }

    function submitAggregate(uint32 t, bytes32 hAgg, string calldata uri, uint64 challengeBlocks, address[] calldata included) external onlyCoordinator {
        Round storage r = rounds[t];
        if (r.submitDeadline == 0 || block.number <= r.submitDeadline || !r.auditRevealed) revert WrongPhase();
        if (r.challengeDeadline != 0) revert AlreadySet();
        if (challengeBlocks == 0) revert InvalidParameters();
        address[] storage participants_ = roundParticipants[t];
        // Finish all selected audits before checking the exact ordered aggregate set.
        for (uint256 i; i < participants_.length; ++i) {
            address client = participants_[i];
            if (isAudited(t, client) && submissions[t][client].status == Status.Submitted)
                revert AuditPending();
        }
        uint256 j;
        for (uint256 i; i < participants_.length; ++i) {
            address client = participants_[i];
            if (submissions[t][client].status == Status.Invalid) continue;
            if (j >= included.length || included[j] != client) revert InvalidParameters();
            ++j;
        }
        if (j != included.length) revert InvalidParameters();
        r.hIncluded = keccak256(abi.encodePacked(included));
        uint256 n = nValidators;
        r.validatorCount = n;
        r.quorum = n == 0 ? 0 : 2 * ((n - 1) / 3) + 1;
        r.challengeDeadline = block.number + challengeBlocks;
        r.hAgg = hAgg;
        r.aggregateUri = uri;
        emit AggregateSubmitted(t, hAgg, uri, r.challengeDeadline, r.quorum, r.hIncluded);
    }

    function revealAudit(uint32 t, bytes32 a) external onlyRegulator {
        Round storage r = rounds[t];
        if (r.submitDeadline == 0 || block.number <= r.submitDeadline) revert WrongPhase();
        if (r.auditRevealed) revert AlreadySet();
        if (keccak256(abi.encodePacked(a)) != r.hAudit) revert InvalidReveal();
        r.auditRevealed = true;
        r.auditSeed = a;
        emit AuditRevealed(t, a);
    }

    function isAudited(uint32 t, address client) public view returns (bool) {
        Round storage r = rounds[t];
        return r.auditRevealed && ((recoveryEnabled && failureCount[client] > 0) ||
            uint256(keccak256(abi.encodePacked(r.auditSeed, t, client))) % 1_000_000 < auditProbPpm);
    }

    function reportAudit(uint32 t, address client, bool pass) external onlyRegulator {
        _reportAudit(t, client, pass, false);
    }

    function reportAuditCoverage(uint32 t, address client, bool pass, bool fullReplay) external onlyRegulator {
        _reportAudit(t, client, pass, fullReplay);
    }

    function reportAuditsBatch(uint32 t, address[] calldata clients, bool[] calldata passes, bool[] calldata fullReplays) external onlyRegulator {
        if (clients.length == 0 || clients.length != passes.length || clients.length != fullReplays.length) revert InvalidParameters();
        for (uint256 i; i < clients.length; ++i) _reportAudit(t, clients[i], passes[i], fullReplays[i]);
    }

    function _reportAudit(uint32 t, address client, bool pass, bool fullReplay) private {
        Submission storage u = submissions[t][client];
        if (!isAudited(t, client)) revert NotAudited();
        if (u.status != Status.Submitted) revert WrongPhase();
        if (recoveryEnabled && failureCount[client] > 0 && !fullReplay) revert InvalidParameters();
        u.status = pass ? Status.AuditPassed : Status.Invalid;
        if (!pass) {
            suspended[client] = true;
            uint32 failures = ++failureCount[client];
            uint32 cooldown = failures == 1 ? 1 : (failures == 2 ? 2 : 4);
            eligibleAt[client] = t + 1 + cooldown;
        }
        emit AuditReported(t, client, pass);
    }

    function challengeAggregate(uint32 t, bytes32 hRecomputed) external {
        Round storage r = rounds[t];
        if (!approved[msg.sender] && validatorIndex[msg.sender] == 0) revert Unauthorized();
        if (r.challengeDeadline == 0 || block.number > r.challengeDeadline) revert WrongPhase();
        if (r.challenger != address(0)) revert AlreadySet();
        r.challenger = msg.sender;
        r.hRecomputed = hRecomputed;
        emit AggregateChallenged(t, msg.sender, hRecomputed);
    }

    function voteChallenge(uint32 t, bool aggregateInvalid) external {
        Round storage r = rounds[t];
        uint256 index = validatorIndex[msg.sender];
        if (index == 0 || index > r.validatorCount) revert Unauthorized();
        if (r.challenger == address(0) || block.number > r.challengeDeadline) revert WrongPhase();
        if (voted[t][msg.sender]) revert AlreadySet();
        voted[t][msg.sender] = true;
        emit ChallengeVoted(t, msg.sender, aggregateInvalid);
        if (aggregateInvalid) {
            r.invalidVotes++;
            if (r.invalidVotes == r.quorum) {
                r.aggregateInvalid = true;
                emit AggregateInvalidated(t);
            }
        }
    }

    function spentVector(address client) public view returns (uint256[] memory) {
        uint256[] storage spent = rdpSpent[client];
        if (spent.length == 0) return new uint256[](K);
        return spent;
    }

    function epsSlack(address client) external view returns (uint256 slack) {
        uint256[] memory spent = spentVector(client);
        for (uint256 k; k < spent.length; ++k) {
            uint256 cap = caps[k];
            if (cap > spent[k] && cap - spent[k] > slack) slack = cap - spent[k];
        }
    }

    function participants(uint32 t) external view returns (address[] memory) {
        return roundParticipants[t];
    }

    function roundInfo(uint32 t) external view returns (Round memory) {
        return rounds[t];
    }
}
