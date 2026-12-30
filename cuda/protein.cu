// One warp per sequence pair. Each lane owns eight query columns. Rows
// cross lane boundaries via shuffles. A second pass records traceback only
// for the selected pairs. No seed, X-drop or band restricts the optimum.
#define ALL_LANES 0xffffffffu
#define TILE 256
#define NEG (-1000000000)
#define AA 25

// A tripeptide index joins up to 32 queries (or translated frames) in a
// single subject scan. Each warp emits one mask for its subject frame.
// Exact tripeptides extend ungapped with a raw X-drop of 15. Surviving
// frame pairs still receive full Smith-Waterman.
extern "C" __global__ void protein_candidates(
    const unsigned char *queries, const unsigned char *subjects, const int *ranges,
    const signed char *weights, int count, unsigned active, unsigned short_queries,
    const int *links, int cutoff, unsigned *selected)
{
    __shared__ int matrix[AA * AA];
    for (int k = threadIdx.x; k < AA * AA; k += blockDim.x)
        matrix[k] = weights[k];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= count) return;
    const int m = ranges[2*id+1];
    const unsigned char *s = subjects + ranges[2*id];
    unsigned keep = m < 14 ? active : short_queries;
    for (long long i64 = lane; i64 < m-2 && keep != active; i64 += 32) {
        int i = (int)i64;
        int a = s[i], b = s[i+1], c = s[i+2];
        if (a>=20 || b>=20 || c>=20) continue;
        // 8,001 offsets cover the 20^3 keys, then one (start, length) per slot.
        int key = (a*20+b)*20+c;
        int head = links[key], stop = links[key+1];
        if (head == stop) continue;
        int seed = matrix[a*AA+a] + matrix[b*AA+b] + matrix[c*AA+c];
        for (int entry = head; entry < stop; ++entry) {
            unsigned data = (unsigned)links[entry], slot = data & 31u;
            unsigned bit = 1u << slot;
            if (keep & bit) continue;
            const unsigned char *q = queries + links[8001+2*slot];
            int n = links[8002+2*slot], j = data >> 5;
            int score = seed;
            #pragma unroll
            for (int dir = -1; dir <= 1 && score<cutoff; dir += 2) {
                int best=0, here=0;
                const int limit = dir<0 ? min(i,j) : min(m-i-3,n-j-3);
                // Fetch two scores together. Apply X-drop after each residue
                // so an early stop never consumes the second score.
                int d = 1;
                for (; d<limit && best-here<=15 && score+best<cutoff; d+=2) {
                    int t=dir<0 ? -d : d+2;
                    int x=matrix[s[i+t]*AA+q[j+t]];
                    int y=matrix[s[i+t+dir]*AA+q[j+t+dir]];
                    here += x;
                    best = max(best, here);
                    if (best-here>15 || score+best>=cutoff) break;
                    here += y;
                    best = max(best, here);
                }
                if (d==limit && best-here<=15 && score+best<cutoff) {
                    int t=dir<0 ? -d : d+2;
                    here+=matrix[s[i+t]*AA+q[j+t]];
                    best=max(best,here);
                }
                score+=best;
            }
            if (score>=cutoff) keep |= bit;
        }
    }
    for (int shift = 16; shift > 0; shift >>= 1)
        keep |= __shfl_down_sync(ALL_LANES, keep, shift);
    if (lane==0) selected[id] = keep;
}

// Each task is [query, subject, n, m, edge, trace, operations].
// edge entries carry the rightmost H and gap states across 256-column panels.
template<bool TRACE>
__device__ void local_sw(
    const unsigned char *queries, const unsigned char *subjects,
    const int *tasks, const signed char *matrix, int count, int2 *edge,
    int *result, unsigned char *directions, unsigned char *operations)
{
    __shared__ int sub[AA * AA];
    for (int j = threadIdx.x; j < AA * AA; j += blockDim.x)
        sub[j] = matrix[j];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= count) return;
    const int *task = tasks + id * 7;
    const unsigned char *q = queries + task[0], *s = subjects + task[1];
    const int n = task[2], m = task[3];
    int2 *seam = edge + task[4];
    int best = 0, q_end = 0, s_end = 0;
    for (int panel = 0; panel < n; panel += TILE) {
        const int left_column = panel + lane * 8;
        const int lanes = min(32, (n - panel + 7) / 8);
        const bool more = panel + TILE < n;
        int residue[8], h[8], f[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            residue[j] = left_column + j < n ? q[left_column + j] : -1;
            h[j] = 0;
            f[j] = NEG;
        }
        int prev = 0, send_h = 0, send_gap = NEG;
        for (int step = 0; step < m + lanes - 1; ++step) {
            const int i = step - lane;
            int left = __shfl_up_sync(ALL_LANES, send_h, 1);
            int gap = __shfl_up_sync(ALL_LANES, send_gap, 1);
            if (lane == 0 && i < m) {
                int2 first = panel == 0 ? make_int2(0, NEG) : seam[i];
                left = first.x;
                gap = first.y;
            }
            // On intermediate panels lane 31 writes an entry after lane 0
            // read it 31 iterations earlier. Synchronize the shared seam.
            if (panel != 0 && more) __syncwarp(ALL_LANES);
            if (i >= 0 && i < m && lane < lanes) {
                int diag = prev;
                prev = left;
                const int row = s[i] * AA;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int up = h[j];
                    const int subst = residue[j] < 0 ? -30 : sub[row + residue[j]];
                    const int v = f[j] - 1, w = gap - 1;
                    const int ext = TRACE ? ((v > up - 12 ? 4 : 0) | (w > left - 12 ? 8 : 0)) : 0;
                    f[j] = max(up - 12, v);
                    gap = max(left - 12, w);
                    const int pair = diag + subst;
                    left = max(max(0, pair), max(f[j], gap));
                    diag = up;
                    h[j] = left;
                    if (TRACE) {
                        const int col = left_column + j;
                        if (col < n) {
                            const int dir = left == 0 ? 0 : left == pair ? 1 : left == f[j] ? 2 : 3;
                            directions[task[5] + i * n + col] = (unsigned char)(dir | ext);
                            if (left > best || (left == best && (i+1 < s_end || (i+1 == s_end && col+1 < q_end)))) {
                                best = left;
                                q_end = col+1;
                                s_end = i+1;
                            }
                        }
                    } else {
                        best = max(best, left);
                    }
                }
                send_h = left;
                send_gap = gap;
                if (more && lane == 31)
                    seam[i] = make_int2(left, gap);
            }
        }
        __syncwarp(ALL_LANES);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int score = __shfl_down_sync(ALL_LANES, best, d);
        if (TRACE) {
            int sq = __shfl_down_sync(ALL_LANES, q_end, d);
            int ss = __shfl_down_sync(ALL_LANES, s_end, d);
            if (score > best || (score == best && (ss < s_end || (ss == s_end && sq < q_end)))) {
                best = score;
                q_end = sq;
                s_end = ss;
            }
        } else {
            best = max(best, score);
        }
    }
    if (lane != 0) return;
    if (!TRACE) {
        result[id] = best;
        return;
    }
    int x = q_end, y = s_end, state = 0, len = 0;
    unsigned char *ops = operations + task[6];
    while (x > 0 && y > 0) {
        int code = directions[task[5] + (y-1)*n + x-1];
        if (state == 0) state = code & 3;
        if (state == 0) break;
        if (state == 1) {
            ops[len++] = q[--x] == s[--y] ? '=' : 'X';
            state = 0;
        } else if (state == 2) {
            ops[len++] = 'D';
            --y;
            state = (code & 4) ? 2 : 0;
        } else {
            ops[len++] = 'I';
            --x;
            state = (code & 8) ? 3 : 0;
        }
    }
    int *out = result + id*6;
    out[0] = best; out[1] = x; out[2] = q_end;
    out[3] = y; out[4] = s_end; out[5] = len;
}

extern "C" __global__ void protein_scores(
    const unsigned char *queries, const unsigned char *subjects,
    const int *tasks, const signed char *matrix, int count, int2 *edge, int *result)
{
    local_sw<false>(queries, subjects, tasks, matrix, count, edge, result, nullptr, nullptr);
}

extern "C" __global__ void protein_trace(
    const unsigned char *queries, const unsigned char *subjects,
    const int *tasks, const signed char *matrix, int count, int2 *edge,
    int *result, unsigned char *directions, unsigned char *operations)
{
    local_sw<true>(queries, subjects, tasks, matrix, count, edge, result, directions, operations);
}

// Positive part of a normal variate. Factor out the density in the far
// lower tail, where direct subtraction loses precision or underflows.
struct Moment { double p, value, log_scale; };

__device__ Moment positive_moment(double mean, double sd) {
    const double x = -mean/sd;
    if (x <= -8.3) return {1.0, mean, 0.0};
    const double log_pdf = -0.5*x*x - 0.9189385332046728;
    if (x >= 6.0) {
        double d = 0.0;
        #pragma unroll
        for (int k = 18; k >= 1; --k) d = k/(x+d);
        double p = 1.0/(x+d);
        return {p, sd*d*p, log_pdf};
    }
    double p = erfc(x * 0.7071067811865475) * 0.5;
    return {p, mean*p + sd*exp(log_pdf), 0.0};
}

// Single-alignment Spouge statistics for BLOSUM62 and gap cost 11+L.
// For large result sets compute all three output columns in one launch.
extern "C" __global__ void protein_estimates(
    const int *scores_and_lengths, const int n, const double db, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int *row = scores_and_lengths + 3*i;
    const double score = row[0], q = row[1], s = row[2], lambda = 0.267;
    double mean = 1.9*score + 24.0*(0.7916 - 1.9);
    double sd = sqrt(fmax(2*42.6028/lambda, 42.6028*score + 24*(4.96466-42.6028)));
    double cov = fmax(2*43.6362/lambda, 43.6362*score + 24*(4.96466-43.6362));
    Moment a = positive_moment(q - mean, sd);
    Moment b = positive_moment(s - mean, sd);
    double area = a.value*b.value + cov*a.p*b.p;
    double nats = lambda*score - log(0.041);
    double le = log(area*(db/s)) + a.log_scale + b.log_scale - nats;
    out[i*3] = nats / log(2.0);
    out[i*3+1] = exp(le);
    out[i*3+2] = le / log(10.0);
}
