// Small diagnostic: position locks versus retained triangle coverage.
import {MeshoptSimplifier} from 'meshoptimizer/simplifier';
await MeshoptSimplifier.ready;
const position=new Float32Array([0,0,0, 1,0,0, 0,1,0, 1,1,0, 10,0,0, 10.01,0,0, 10,.01,0]);
const indices=new Uint32Array([0,1,2, 1,3,2, 4,5,6]);
const attributes=new Float32Array(7*3);
for(let i=0;i<7;i++)attributes[i*3+2]=1;
const locks=new Uint8Array([1,1,1,1,1,0,0]);
const originalPosition=position.slice();
const [result,error]=MeshoptSimplifier.simplifyWithAttributes(indices,position,3,attributes,3,[.5,.5,.5],locks,6,.1,['ErrorAbsolute','RegularizeLight']);
console.log(JSON.stringify({inputTriangles:3,outputTriangles:result.length/3,lockedVerticesMissingFromTriangleIndices:[...locks.keys()].filter(i=>locks[i]&&!result.includes(i)),outputIndices:[...result],inputPositionBufferUnchanged:originalPosition.every((v,i)=>v===position[i]),flags:['ErrorAbsolute','RegularizeLight'],error,scope:'Synthetic position-lock contract probe only; no outfit or mesh files changed.'},null,2));
