# Lab 01.11: high-dimensional geometry

**Part 1** measures concentration of measure: Gaussian vectors in $d$ dimensions have norm $\sqrt{d} \pm O(1)$, random unit vectors are nearly orthogonal with cosines of size $1/\sqrt{d}$, and almost all of a high-dimensional ball's volume is near its surface and almost all of a sphere is near any equator.

**Part 2** checks the Johnson-Lindenstrauss lemma: 300 points in 5,000 dimensions projected with a random Gaussian or random sign matrix to a few hundred dimensions keep every pairwise distance within 30%.

**Part 3** shows why exact nearest-neighbor search degrades as dimension grows (all distances become nearly equal), and implements random-hyperplane locality-sensitive hashing, which finds the most similar vector for over 90% of queries while scanning under 2% of the data.

**Part 4** turns to superposition.
You will count how many nearly orthogonal directions fit in $d$ dimensions, far more than $d$.
Then you will reproduce the toy model of Elhage et al. (2022), in which a 5-dimensional bottleneck stores 10 sparse features as antipodal pairs, and more as the features get sparser.

Read lesson 01.11 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.11-highdim
```

The superposition test trains three tiny models and takes about 5 seconds.

## Hints

- Normalizing Gaussian vectors gives exactly the uniform distribution on the sphere, because the Gaussian density depends only on the norm (lesson 01.03).
- `pairwise_cosines`: normalize the rows, form the Gram matrix, and read off its upper triangle with `np.triu_indices(n, k=1)`.
- `knn`: `np.argpartition(D, k - 1, axis=1)[:, :k]` finds the $k$ smallest in each row in linear time, unordered; then sort those $k$ with `np.take_along_axis`.
- `hyperplane_hash`: `(X @ planes > 0)` is a boolean matrix; multiply it (as integers) by the vector of powers of two.
- `lsh_search`: build each table as a dictionary from bucket id to a list of point indices, then take the union of the query's buckets across tables.

## Stretch goals

- Plot the histogram of pairwise cosines for $d = 3, 30, 300, 3000$ and overlay the $N(0, 1/d)$ density.
- Plot LSH recall against the fraction scanned for several (tables, bits) settings: this curve is the tradeoff every approximate nearest-neighbor index (Unit 16) is tuned on.
- Vary the importance decay and the sparsity in the toy model and map out the "phase diagram" of which features are represented, as in Elhage et al.
