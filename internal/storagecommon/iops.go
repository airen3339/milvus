// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package storagecommon

import (
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// SetStorageIopsConfig copies the process-wide storage IOPS settings into a
// StorageConfig while preserving proto presence for an explicit max rate of 0.
func SetStorageIopsConfig(config *indexpb.StorageConfig, params *paramtable.ComponentParam) {
	if config == nil {
		return
	}
	initialRate := params.CommonCfg.StorageIopsInitialRate.GetAsUint32()
	maxRate := params.CommonCfg.StorageIopsMaxRate.GetAsUint32()
	config.IopsInitialRate = &initialRate
	config.IopsMaxRate = &maxRate
}

// GetStorageIopsConfig resolves an incoming StorageConfig. Missing fields are
// produced by older components during rolling upgrades and use storage defaults.
func GetStorageIopsConfig(config *indexpb.StorageConfig) (uint32, uint32) {
	initialRate := paramtable.DefaultStorageIopsInitialRate
	maxRate := paramtable.DefaultStorageIopsMaxRate
	if config == nil {
		return initialRate, maxRate
	}
	if config.IopsInitialRate != nil {
		initialRate = config.GetIopsInitialRate()
	}
	if config.IopsMaxRate != nil {
		maxRate = config.GetIopsMaxRate()
	}
	return initialRate, maxRate
}
