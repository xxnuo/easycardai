/**
 * `stdlib/index.ts` — Barrel Entry for the External TypeScript Standard Library.
 *
 * - `core.ts`: 5 Pure VM First-Class Primitives (`Card`, `Zone`, `Money`, `Pattern`, `Block`, `defineProgram`)
 * - `cards.ts`: Common card/tile set generators (`Cards`)
 * - `patterns.ts`: Common multiset & partition pattern combinators (`Patterns`)
 * - `flows.ts`: Common basic-block control-flow combinators (`Flows`, `Transfers`)
 */

export * from "./core";
export * from "./cards";
export * from "./patterns";
export * from "./flows";
export * from "./betting";
